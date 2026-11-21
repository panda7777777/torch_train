"""CIFAR-10 + 小型 Vision Transformer：数据、训练、评估、保存与预测。"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# 实验时一次只改一个参数，便于将验证集上的变化与这次修改联系起来。
EPOCHS = 5             # 每轮遍历一次训练集。
BATCH_SIZE = 64        # 用一批图片的平均损失计算一次参数更新。
LEARNING_RATE = 0.001  # 控制 Adam 沿梯度调整参数的步幅。
SEED = 42              # 固定模型初始化、数据划分和打乱顺序的随机起点。
NUM_WORKERS = 0        # 在主进程读取数据，方便在调试器里查看每一批图片。
# 路径以脚本所在位置为准，从其他目录启动也能找到同一份数据。
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def create_dataloaders():
    """返回训练、验证和测试三个加载器，每批包含图片及其对应的整数类别标签。"""
    # CIFAR-10 的 RGB 像素取值为 0～255。ToTensor 将像素除以 255，
    # 并把通道放到第一维。Normalize 再对三个通道分别计算 (x - 0.5) / 0.5。
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    full_train = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform)
    test_data = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform)

    # 把官方的 50,000 张训练图片拆为 45,000 张训练样本与 5,000 张验证样本。
    # 固定划分后，调整学习率等参数时能在同一批验证图片上比较结果。
    train_size = int(0.9 * len(full_train))
    train_data, val_data = random_split(
        full_train,
        [train_size, len(full_train) - train_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    # shuffle 每轮重新打乱训练顺序。单张图片和标签始终配对取出，组成
    # [B, 3, 32, 32] 的图片和 [B] 的标签。最后一批的 B 可能小于 64。
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    return train_loader, val_loader, test_loader


class TinyViT(nn.Module):
    """输入 [B, 3, 32, 32]，输出 [B, num_classes]；B 表示批次大小。"""

    def __init__(self, num_classes=10):
        super().__init__()
        # 步长与块边长同为 4，相邻块刚好首尾相接。横、纵各 8 块，
        # 因此每张图片产生 64 块，每块含 3 个通道 × 4 × 4 = 48 个像素值。
        self.patches = nn.Unfold(kernel_size=4, stride=4)
        # 所有图像块共用同一个线性层，各自转换成一个 64 维向量（token）。
        self.embedding = nn.Linear(48, 64)
        # 64 个位置各自学习一个向量，表示块在图片中的位置。第一维为 1，
        # 相加时会广播给整批图片。nn.Parameter 让优化器能够更新这些向量。
        self.position = nn.Parameter(torch.randn(1, 64, 64) * 0.02)
        # 每层的 4 个注意力头分别学习同一张图中各块之间的关联。随后前馈网络
        # 将各块的 64 维特征扩到 128 维再映回 64 维。残差连接把输入加回
        # 子层输出，LayerNorm 对每个块的特征做归一化。两层各自学习参数。
        self.encoder = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=128,
                dropout=0.1, activation="gelu", batch_first=True,
            )
            for _ in range(2)
        ])
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, images):
        """把一批图片转换成每张图的类别分数，每行对应一张图，每列对应一个类别。"""
        # Unfold 输出 [B, 48, 64]（像素值在前、块在后）。转置后最后一维
        # 是每块的 48 个值，线性层就能独立处理每个块。
        patches = self.patches(images).transpose(1, 2)  # [B, 64, 48]
        tokens = self.embedding(patches) + self.position  # [B, 64, 64]
        # 编码器使用 [批次, 块数, 特征数]。此时两个维度恰好都是 64，
        # mean(dim=1) 取的是同一张图的所有块的平均值，保留 64 个特征。
        tokens = self.encoder(tokens)
        features = tokens.mean(dim=1)  # 汇总所有图像块：[B, 64]
        return self.classifier(features)  # 原始类别分数 logits，不做 softmax


def train_one_epoch(model, loader, criterion, optimizer, device):
    """用训练集更新一轮参数，返回每张图片的平均损失和预测正确的比例。"""
    model.train()  # 开启训练模式（例如启用 dropout）。
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        # 模型、输入和标签须在同一设备上，前向计算和损失计算才能执行。
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()  # 清空上一个批次的梯度，避免意外累加。
        logits = model(images)  # 前向计算。
        # labels[i] 指明第 i 张图片的真实类别。交叉熵在内部处理原始分数，
        # 模型分配给真实类别的概率越小，这张图片的损失就越大。
        loss = criterion(logits, labels)
        loss.backward()  # 反向传播：计算各参数的梯度。
        optimizer.step()  # 根据梯度更新参数。

        # loss 是本批的均值，乘以实际图片数还原成本批总损失。
        # argmax(dim=1) 为每张图选出分数最高的类别，再与真实标签逐一比较。
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()  # 评估不计算梯度，减少内存与计算开销。
def evaluate(model, loader, criterion, device):
    """在传入的验证集或测试集上统计指标。整个过程中只读取模型参数。"""
    model.eval()  # 关闭 dropout；这与禁用梯度是两件不同的事。
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    """依次准备数据、训练并验证模型、恢复最后一轮权重，再进行测试和单图预测。"""
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备：{device}", flush=True)
    train_loader, val_loader, test_loader = create_dataloaders()
    print(f"样本数：训练 {len(train_loader.dataset)}，"
          f"验证 {len(val_loader.dataset)}，测试 {len(test_loader.dataset)}")

    model = TinyViT().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 训练指标来自参数逐批更新的过程。验证指标使用这一轮结束时的同一组参数，
    # 衡量模型在未参与更新的图片上的表现。
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch}/{EPOCHS} | "
              f"训练 loss={train_loss:.4f}, acc={train_acc:.2%} | "
              f"验证 loss={val_loss:.4f}, acc={val_acc:.2%}", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT_DIR / "tiny_vit_cifar10.pth"
    # state_dict 按名称记录权重等张量。恢复时需先创建相同的网络结构，
    # map_location 让权重载入当前设备，便于在 CPU 上使用 GPU 训练的模型。
    torch.save(model.state_dict(), checkpoint)
    print(f"已保存模型权重：{checkpoint}")

    # 新建同结构模型并加载权重，演示如何恢复模型进行预测。
    restored_model = TinyViT().to(device)
    restored_model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_loss, test_acc = evaluate(restored_model, test_loader, criterion, device)
    print(f"测试 loss={test_loss:.4f}, acc={test_acc:.2%}")

    image, label = test_loader.dataset[0]
    restored_model.eval()
    with torch.no_grad():
        # 单张图片也需要补上批次维度：[3, 32, 32] -> [1, 3, 32, 32]。
        prediction = restored_model(image.unsqueeze(0).to(device)).argmax(dim=1).item()
    # 网络输出的是 0～9 的类别索引，按数据集的类别顺序映射为可读名称。
    classes = test_loader.dataset.classes
    print(f"单图预测：{classes[prediction]}；真实类别：{classes[label]}")


if __name__ == "__main__":
    main()
