"""用 NumPy 从零实现双特征线性回归。"""

import numpy as np


def main():
    # 每行是一条样本，两列分别存 x1 和 x2。
    rng = np.random.default_rng(42)
    num_samples = 100
    X = rng.standard_normal((num_samples, 2))

    # 用已知公式 y = 2*x1 - 3*x2 + 1 生成标签。
    true_w = np.array([[2.0], [-3.0]])
    true_b = 1.0
    y = X @ true_w + true_b

    w = np.zeros((2, 1))
    b = 0.0
    learning_rate = 0.1
    num_steps = 100

    print(f"X.shape = {X.shape}, w.shape = {w.shape}, y.shape = {y.shape}")

    for step in range(num_steps):
        # (100, 2) @ (2, 1) -> (100, 1)，偏置 b 加到每条预测上。
        y_pred = X @ w + b
        error = y_pred - y
        loss = np.mean(error**2)

        if step % 20 == 0:
            print(f"Step {step:3d} | MSE = {loss:.8g}")

        # X.T 把每列特征分别与误差相乘并求和，得到两个权重的梯度。
        grad_w = (2.0 / num_samples) * (X.T @ error)
        grad_b = 2.0 * np.mean(error)

        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

    # 用最后一次更新得到的参数重新计算损失。
    y_pred = X @ w + b
    final_loss = np.mean((y_pred - y) ** 2)
    print(f"Step {num_steps:3d} | MSE = {final_loss:.8g}")
    print(f"y_pred.shape = {y_pred.shape}")
    print(f"Learned: w1 = {w[0, 0]:.4f}, w2 = {w[1, 0]:.4f}, b = {b:.4f}")
    print(f"True:    w1 = {true_w[0, 0]:.4f}, w2 = {true_w[1, 0]:.4f}, b = {true_b:.4f}")


if __name__ == "__main__":
    main()
