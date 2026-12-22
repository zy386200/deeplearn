"""Class 6-3：自己实现多头因果自注意力的拆头、计算、合头。

运行：/opt/sglang/bin/python multihead_attention_codex.py
"""

import math

import torch
from torch import nn


class MultiHeadCausalAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size 必须能被 num_heads 整除")
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        # 一次得到 Q/K/V，总共 3*C 维，再沿最后一维切成三份。
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, show_shapes: bool = False):
        batch_size, time_steps, hidden_size = x.shape  # (B,T,C)
        q, k, v = self.qkv(x).chunk(3, dim=-1)  # 每个仍是 (B,T,C)

        def split_heads(tensor):
            # (B,T,C) -> (B,T,H,d)  -> (B,H,T,d)。
            return tensor.reshape(batch_size, time_steps, self.num_heads,
                                  self.head_size).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)
        # scores: (B,H,T,T)；布尔掩码 (T,T) 会广播到每批、每个头。
        mask = torch.ones(time_steps, time_steps, device=x.device,
                          dtype=torch.bool).tril()
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        values = weights @ v  # (B,H,T,d)

        # (B,H,T,d) -> (B,T,H,d) -> (B,T,C)。
        combined = values.transpose(1, 2).contiguous().reshape(
            batch_size, time_steps, hidden_size)
        output = self.output_projection(combined)  # (B,T,C)
        if show_shapes:
            print("输入：", tuple(x.shape))
            print("拆头后 Q/K/V：", tuple(q.shape), tuple(k.shape), tuple(v.shape))
            print("分数与权重：", tuple(scores.shape), tuple(weights.shape))
            print("合头后 / 投影后：", tuple(combined.shape), tuple(output.shape))
            print("第一个头、第一个位置的权重：", weights[0, 0, 0].detach())
        return output


def main():
    torch.manual_seed(42)
    x = torch.randn(2, 4, 8)  # B=2，T=4，C=8；H=2，每头 d=4。
    attention = MultiHeadCausalAttention(hidden_size=8, num_heads=2)
    output = attention(x, show_shapes=True)
    assert output.shape == x.shape
    # 若改 num_heads=4，则每头 d=2；模型的输入输出仍为 (2,4,8)。


if __name__ == "__main__":
    main()
