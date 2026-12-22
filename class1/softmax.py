import torch
import torch.nn as nn

torch.manual_seed(42)

centers = torch.tensor([[-2.0, -2.0],
                       [2.0, -2.0],
                       [0.0, 2.0]])
y = torch.arange(3).repeat_interleave(50)
noise = 0.5 * torch.randn(len(y), 2)
x = centers[y] + noise

model = nn.Linear(2, 3)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(300):
    optimizer.zero_grad()
    y_pred = model(x)
    loss = loss_fn(y_pred, y)
    loss.backward()
    optimizer.step()

    print(f"step {step} , loss {loss}")

with torch.no_grad():
    new_X = torch.tensor([[-2.0, -1.5], [2.0, -1.5], [0.0, 1.5]])
    new_logits = model(new_X)
    predicted_labels = new_logits.argmax(dim=1)
    print(predicted_labels)
