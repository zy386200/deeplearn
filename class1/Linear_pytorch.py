import torch
import torch.nn as nn

torch.manual_seed(42)
X = torch.randn(100, 2)
true_w = torch.tensor([[2.0],
                       [-3.0]])
true_b = torch.tensor(1.0)
y = X @ true_w + true_b

class Linear_pytorch(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Linear = nn.Linear(2, 1)

    def forward(self, x):
        return self.Linear(x)

model = Linear_pytorch()

num_steps = 500
function_loss = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(num_steps):
    y_pred = model(X)
    loss = function_loss(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"epochs {step} , loss {loss} , w {model.Linear.weight.data.numpy()} , b {model.Linear.bias.data.numpy()}")

