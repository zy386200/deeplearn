"""用 PyTorch 重写 Linear.py 里的双特征线性回归。"""

import numpy as np
import torch
from torch import nn


def main():
    # 沿用 Linear.py 的随机种子和数据公式，把特征转成 PyTorch 张量。
    rng = np.random.default_rng(42)
    num_samples = 100
    X = torch.tensor(rng.standard_normal((num_samples, 2)), dtype=torch.float32)
    true_w = torch.tensor([[2.0], [-3.0]])
    true_b = 1.0
    y = X @ true_w + true_b

    # 两个输入特征，一个预测值。和 Linear.py 一样从零开始。
    model = nn.Linear(in_features=2, out_features=1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    num_steps = 1000

    for step in range(num_steps):
        # PyTorch 会累加梯度，先清掉上一轮的梯度。
        optimizer.zero_grad()

        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        loss.backward()  # 梯度会存到 model.weight.grad 和 model.bias.grad。

        if step % 200 == 0:
            print(f"Step {step:4d} | MSE = {loss.item():.8g}")
        if step == 0:
            grad_w = model.weight.grad[0].tolist()
            grad_b = model.bias.grad.item()
            print(f"First gradients: dw = {grad_w}, db = {grad_b:.6f}")

        optimizer.step()  # 用这一轮的梯度更新权重和偏置。

    with torch.no_grad():
        y_pred = model(X)
        final_loss = loss_fn(y_pred, y).item()
        w1, w2 = model.weight[0].tolist()
        b = model.bias.item()

    print(f"Step {num_steps:4d} | MSE = {final_loss:.8g}")
    print(f"y_pred.shape = {tuple(y_pred.shape)}")
    print(f"Learned: w1 = {w1:.6f}, w2 = {w2:.6f}, b = {b:.6f}")


if __name__ == "__main__":
    main()
