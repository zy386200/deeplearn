import math
import torch
from torch import nn


def main():
    torch.manual_seed(42)
    X = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]
    )  # (B,T,H)

    batch_size, time_steps, hidden_size = X.shape
    key_size = 2
    value_size = 3

    q = nn.Linear(hidden_size, key_size, bias=False)(X)  # (B,T,K)
    k = nn.Linear(hidden_size, key_size, bias=False)(X)
    v = nn.Linear(hidden_size, value_size, bias=False)(X)  # (B,T,V)

    scores = q @ k.transpose(-2, -1) / math.sqrt(key_size)  # (B,T,T)
    weights = torch.softmax(scores, dim=-1)  # (B,T,T)
    output = weights @ v  # (B,T,V)

    print(
        "x / Q / K / V：",
        tuple(X.shape),
        tuple(q.shape),
        tuple(k.shape),
        tuple(v.shape),
    )
    print(
        "scores / weights / output：",
        tuple(scores.shape),
        tuple(weights.shape),
        tuple(output.shape),
    )
    print("第 0 个 token 看三个位置的权重：", weights[0, 0].detach())
    print("这三个权重的和：", weights[0, 0].sum().item())
    print("-------------------------------------------")
    print(f"x:{X}, q:{q}, k:{k}, v:{v}, scores:{scores}, weights:{weights}, output:{output}")


if __name__ == "__main__":
    main()
