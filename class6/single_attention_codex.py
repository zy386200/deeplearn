"""Class 6-1：亲手计算单头缩放点积自注意力。

运行：/opt/sglang/bin/python single_attention_codex.py
本例不训练，重点是理解 Q/K/V、分数矩阵和每一步的形状。
"""

import math

import torch
from torch import nn


def main():
    torch.manual_seed(42)
    # B=1 条序列，T=3 个 token，每个 token 用 C=4 个数表示。
    x = torch.tensor([[[1., 0., 0., 0.],
                       [0., 1., 0., 0.],
                       [0., 0., 1., 0.]]])  # (B,T,C)
    batch_size, time_steps, hidden_size = x.shape
    key_size = 2  # 查询 Q、键 K 的最后一维 d_k。
    value_size = 3  # 值 V 的最后一维；可以与 d_k 不同。

    # 三个线性层分别把每个 token 投影为查询、键和值。
    # Linear 只作用于最后一维；B、T 两维保持不变。
    q = nn.Linear(hidden_size, key_size, bias=False)(x)  # (B,T,d_k)
    k = nn.Linear(hidden_size, key_size, bias=False)(x)  # (B,T,d_k)
    v = nn.Linear(hidden_size, value_size, bias=False)(x)  # (B,T,d_v)

    # K 的末两维由 (T,d_k) 变为 (d_k,T)，做矩阵乘法。
    # scores[b,i,j]：第 i 个 token 的查询与第 j 个 token 的键的匹配分数。
    scores = q @ k.transpose(-2, -1) / math.sqrt(key_size)  # (B,T,T)
    weights = torch.softmax(scores, dim=-1)  # 每个查询沿所有键位置 j 归一化。
    output = weights @ v  # (B,T,T) @ (B,T,d_v) -> (B,T,d_v)

    print("x / Q / K / V：", tuple(x.shape), tuple(q.shape),
          tuple(k.shape), tuple(v.shape))
    print("scores / weights / output：", tuple(scores.shape),
          tuple(weights.shape), tuple(output.shape))
    print("第 0 个 token 看三个位置的权重：", weights[0, 0].detach())
    print("这三个权重的和：", weights[0, 0].sum().item())
    # 本例没有遮住未来位置，因此第 0 个 token 也能读取后面的 token。
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, time_steps))


if __name__ == "__main__":
    main()
