from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parent.parent
BARCH_SIZE = 256
NUM_EPOCHS = 2

def validation_accuracy(model, valid_set, device):
    model.eval()
    correct = 0
    total = 0

    valid_loader = DataLoader(valid_set,
                              batch_size=BARCH_SIZE,
                              shuffle=True,
                              generator=torch.Generator().manual_seed(42)
                              )

    with torch.no_grad():
        for images, labels in valid_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total

def train(model, train_set, valid_set, device):
    train_loader = DataLoader(train_set, batch_size=BARCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(42))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        train_loss = total_loss / len(train_set)
        print(f"epoch: {epoch}   ,train_loss: {train_loss}")
        print(validation_accuracy(model, valid_set, device))



def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备 ： {device}")

    dataset = datasets.FashionMNIST(root=DATA_DIR, train=True, transform=transforms.ToTensor(), download=False)

    train_set, valid_set = random_split(dataset, [50_000, 10_000], generator=torch.Generator().manual_seed(42))

    cnn_model = nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2, bias=0),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
        nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0, bias=0),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
        nn.Flatten(),
        nn.Linear(400, 120),
        nn.ReLU(),
        nn.Linear(120, 84),
        nn.ReLU(),
        nn.Linear(84, 10)
        )

    cnn_model = cnn_model.to(device)
    train(cnn_model, train_set, valid_set, device)
    # x = torch.zeros(1, 1, 28, 28)
    # print(cnn_model(x).shape)
    save_path = Path(__file__).resolve().parent / "lenet_weights.pth"
    weights = cnn_model.state_dict()
    for name, tensor in weights.items():
        print(name, tensor.shape)
    torch.save(weights, save_path)
    print(f"模型已经保存到路径：{save_path}")

if __name__ =="__main__":
    main()