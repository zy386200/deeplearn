from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parent.parent
BARCH_SIZE = 256
NUM_EPOCHS = 15

def validation_accuracy(model, valid_set):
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
            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total

def train_model(model, train_set):
    train_loader = DataLoader(train_set,
                              batch_size=BARCH_SIZE,
                              shuffle=True,
                              generator=torch.Generator().manual_seed(42))
    

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        train_loss = total_loss / len(train_set)
        print(f"epoch: {epoch}   ,train_loss: {train_loss}")

    



def main():
    torch.manual_seed(42)
    dataset = datasets.FashionMNIST(root=DATA_DIR,
                                    train=True,
                                    transform=transforms.ToTensor(),
                                    download=False)
    train_set, valid_set = random_split(dataset,
                                        [50_000, 10_000],
                                        generator=torch.Generator().manual_seed(42))

    mlp_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
        )

    train_model(mlp_model, train_set)
    accuracy = validation_accuracy(mlp_model, valid_set)
    print(f"accuracy:{accuracy}")


if __name__ == "__main__":
    main()