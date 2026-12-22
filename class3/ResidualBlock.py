from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parent.parent
BATCH_SIZE = 256
NUM_EPOCHS = 20

def validation_accuracy(model, valid_set, device):
    model.eval()
    correct = 0
    total = 0

    valid_loader = DataLoader(valid_set,
                              batch_size=BATCH_SIZE,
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

def train(model, train_loader, valid_set, device):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        count = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            count += len(images)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        train_loss = total_loss / count
        print(f"epoch: {epoch}   ,train_loss: {train_loss}")
        print(validation_accuracy(model, valid_set, device))

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, strides= 1, use_1x1conv = False):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=strides)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if use_1x1conv:
            self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=strides)
        else:
            self.conv3 = None

    def forward(self, X):
        Y = self.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.conv3(X)
        Y = Y + X
        return F.relu(Y)
        


def resnet_block(in_channels, out_channels, num_residuals, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(ResidualBlock(in_channels, out_channels, strides=2, use_1x1conv=True))
        else:
            blk.append(ResidualBlock(out_channels, out_channels))

    return blk


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42)
    dataset = datasets.FashionMNIST(root=DATA_DIR, train=True, transform=transforms.ToTensor(), download=False)
    train_set, valid_set = random_split(dataset, [50_000, 10_000], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(42))



    b1 = nn.Sequential(nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
                    nn.BatchNorm2d(64), nn.ReLU(),
                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
    b2 = nn.Sequential(*resnet_block(64, 64, 2, first_block=True))
    b3 = nn.Sequential(*resnet_block(64, 128, 2))
    b4 = nn.Sequential(*resnet_block(128, 256, 2))
    b5 = nn.Sequential(*resnet_block(256, 512, 2))

    net = nn.Sequential(b1, b2, b3, b4, b5,
                        nn.AdaptiveAvgPool2d((1,1)),
                        nn.Flatten(), nn.Linear(512, 10))

    net.to(device)
    train(net, train_loader, valid_set, device)

if __name__ == "__main__":
    main()