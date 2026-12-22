"""用 PyTorch 训练一个三分类的 Softmax 回归模型。"""

import torch
from torch import nn


def main():
    torch.manual_seed(42)

    # 每个类别有一个中心点，在中心附近生成 50 条训练样本。
    centers = torch.tensor([[-2.0, -2.0], [2.0, -2.0], [0.0, 2.0]])
    y = torch.arange(3).repeat_interleave(50)  # 类别编号 0、1、2。
    noise = 0.5 * torch.randn(len(y), 2)
    X = centers[y] + noise

    # 两个输入特征，输出三个类别各自的分数（logits）。
    model = nn.Linear(2, 3)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    print(f"X.shape = {tuple(X.shape)}, y.shape = {tuple(y.shape)}")

    for step in range(100):
        optimizer.zero_grad()
        logits = model(X)  # (150, 3)，每一行对应一条样本。
        loss = loss_fn(logits, y)  # 直接传原始分数和类别编号。
        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            print(f"Step {step:3d} | Loss = {loss.item():.4f}")

    with torch.no_grad():
        final_logits = model(X)
        final_loss = loss_fn(final_logits, y)
        print(f"Step 100 | Loss = {final_loss.item():.4f}")
        print(f"logits.shape = {tuple(final_logits.shape)}")

        # 另外挑三个点，看看模型分别判成哪一类。
        new_X = torch.tensor([[-2.0, -1.5], [2.0, -1.5], [0.0, 1.5]])
        new_logits = model(new_X)
        predicted_classes = new_logits.argmax(dim=1)

        # 手算第一个点的 softmax。先减最大值，防止 exp 的结果过大。
        scores = new_logits[0]
        exp_scores = torch.exp(scores - scores.max())
        probabilities = exp_scores / exp_scores.sum()

        print("Predicted classes:", predicted_classes.tolist())
        print("First point logits:", [round(value, 4) for value in scores.tolist()])
        print("First point probabilities:", [round(value, 4) for value in probabilities.tolist()])


if __name__ == "__main__":
    main()
