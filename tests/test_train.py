"""离线验证教学流程：无需下载 CIFAR-10，也无需 GPU。"""

import io
import math
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import TinyViT, evaluate, train_one_epoch


class TrainingTests(unittest.TestCase):
    """用少量人工生成的数据检查训练流程，不以分类准确率衡量模型效果。"""

    @classmethod
    def setUpClass(cls):
        # 小批次测试限制 CPU 线程数，减少线程调度开销；结束时恢复原设置。
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        # 每项测试使用固定随机种子，让模型初始化与输入数据便于复现。
        torch.manual_seed(42)

    def test_cpu_training_updates_parameters(self):
        """检查真实 ViT 能在 CPU 上完成一次参数更新，并输出十分类分数。

        随机图片只用于验证计算流程；一次更新不要求准确率提高或损失下降。
        """
        model = TinyViT()
        images = torch.randn(4, 3, 32, 32)
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 2, 3])), batch_size=4)
        # clone 保留更新前的独立副本，避免“前后权重”实际指向同一份数据。
        before = model.classifier.weight.detach().clone()
        model.eval()  # 训练函数必须主动切回训练模式。

        loss, accuracy = train_one_epoch(
            model, loader, nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters(), lr=0.001), torch.device("cpu"),
        )

        self.assertTrue(model.training)
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(0 <= accuracy <= 1)
        self.assertFalse(torch.equal(before, model.classifier.weight))
        self.assertTrue(torch.isfinite(model.classifier.weight.grad).all().item())
        with torch.no_grad():
            self.assertEqual(model(images).shape, (4, 10))

    def test_evaluation_disables_gradients_and_preserves_weights(self):
        """检查评估只读取模型：关闭训练行为和梯度记录，且不修改权重。

        eval() 不会自动关闭梯度，因此同时观察模式、梯度开关和输出张量。
        """
        model = TinyViT()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        images = torch.randn(3, 3, 32, 32, requires_grad=True)
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 2])), batch_size=2)
        forward_states = []
        # 临时 hook 在每次前向计算后收集状态，不需要修改被测试的模型代码。
        hook = model.register_forward_hook(
            lambda module, inputs, output: forward_states.append(
                (module.training, torch.is_grad_enabled(), output.requires_grad)
            )
        )
        try:
            evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))
        finally:
            hook.remove()

        self.assertEqual(forward_states, [(False, False, False)] * 2)
        self.assertIsNone(images.grad)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)

    def test_predictions_do_not_depend_on_other_images_in_batch(self):
        """检查注意力只关联同一张图片中的图像块，不混入其他图片的信息。

        同一图片单独预测与放入批次预测应一致，可检出 batch_first 配置错误。
        """
        model = TinyViT().eval()
        image = torch.randn(1, 3, 32, 32)
        companions = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            alone = model(image)
            batched = model(torch.cat([companions[:1], image, companions[1:]]))[1:2]
        # 不同批次大小可能采用不同计算路径，允许很小的浮点舍入差异。
        torch.testing.assert_close(alone, batched, rtol=1e-5, atol=1e-6)

    def test_saved_weights_restore_identical_predictions(self):
        """检查保存的参数足以让一个新模型恢复相同的预测结果。

        两个模型均处于评估模式，排除 dropout 随机性后再比较完整类别分数。
        """
        model = TinyViT().eval()
        images = torch.randn(2, 3, 32, 32)
        # 内存缓冲区像文件一样支持保存和读取，无需创建临时权重文件。
        checkpoint = io.BytesIO()
        torch.save(model.state_dict(), checkpoint)
        # 写入后游标位于末尾，读取前需移回开头。
        checkpoint.seek(0)
        restored = TinyViT().eval()
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

        with torch.no_grad():
            torch.testing.assert_close(model(images), restored(images), rtol=0, atol=0)

    def test_metrics_weight_the_short_final_batch_by_sample_count(self):
        """检查训练与评估的指标都按样本统计，而非给每个批次相同权重。

        三个样本按 2+1 分批；正确结果应等于一次处理全部样本得到的损失。
        """
        # 最后一个样本预测错误且损失较大，可以检出“平均各批次均值”的错误。
        logits = torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 4.0, 0.0]])
        labels = torch.tensor([0, 1, 0])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        model = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            # 单位矩阵让模型原样输出已知分数，只考察指标累计是否正确。
            model.weight.copy_(torch.eye(3))
        criterion = nn.CrossEntropyLoss()
        expected_loss = criterion(logits, labels).item()
        # 学习率为零，使训练与评估均可对照同一组已知分数。
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        metrics = [
            evaluate(model, loader, criterion, torch.device("cpu")),
            train_one_epoch(model, loader, criterion, optimizer, torch.device("cpu")),
        ]
        for loss, accuracy in metrics:
            self.assertAlmostEqual(loss, expected_loss, places=6)
            self.assertAlmostEqual(accuracy, 2 / 3)


if __name__ == "__main__":
    unittest.main()
