"""在 Fashion-MNIST 上比较 Softmax 回归和单隐藏层 MLP。"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# torchvision 会在脚本所在目录下查找 FashionMNIST/raw。
DATA_DIR = Path(__file__).resolve().parent.parent
BATCH_SIZE = 256
NUM_EPOCHS = 3


def validation_accuracy(model, valid_loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def train_model(name, model, train_set, valid_loader):
    # 两个模型分别从同一个随机种子开始打乱数据，批次顺序就相同。
    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    print(f"\n{name}")
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            # loss 是当前批次的均值，乘批次大小后才能按样本求整轮均值。
            total_loss += loss.item() * labels.size(0)

        train_loss = total_loss / len(train_set)
        valid_acc = validation_accuracy(model, valid_loader)
        print(f"Epoch {epoch} | train loss = {train_loss:.4f} | val acc = {valid_acc:.2%}")


def main():
    torch.manual_seed(42)
    dataset = datasets.FashionMNIST(
        root=DATA_DIR, train=True, transform=transforms.ToTensor(), download=False
    )
    train_set, valid_set = random_split(
        dataset, [50_000, 10_000], generator=torch.Generator().manual_seed(42)
    )
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE)

    # 图像为 (1, 28, 28)。Flatten 把每张图变成 784 个特征。
    softmax_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 10),
    )
    mlp_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

    image, _ = train_set[0]
    print(f"One image: {tuple(image.shape)} | train: {len(train_set)} | val: {len(valid_set)}")
    train_model("Softmax regression", softmax_model, train_set, valid_loader)
    train_model("MLP (784 -> 128 -> 10)", mlp_model, train_set, valid_loader)


if __name__ == "__main__":
    main()
