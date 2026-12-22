"""Class 7-2：小型 decoder-only GPT 的模型结构与单批损失。

运行：/opt/sglang/bin/python model_codex.py
延续 class6 的 Q/K/V、因果掩码、残差、LayerNorm 和位置嵌入。
"""

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size 必须被 num_heads 整除")
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        batch_size, time_steps, hidden_size = x.shape  # (B,T,C)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(tensor):
            return tensor.reshape(batch_size, time_steps, self.num_heads,
                                  self.head_size).transpose(1, 2)  # (B,H,T,d)

        q, k, v = map(split_heads, (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)  # (B,H,T,T)
        mask = torch.ones(time_steps, time_steps, dtype=torch.bool,
                          device=x.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        values = weights @ v  # (B,H,T,d)
        combined = values.transpose(1, 2).contiguous().reshape(
            batch_size, time_steps, hidden_size)  # (B,T,C)
        return self.projection(combined)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = CausalSelfAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(nn.Linear(hidden_size, 4 * hidden_size),
                                 nn.GELU(), nn.Linear(4 * hidden_size, hidden_size))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))  # 两侧均为 (B,T,C)。
        return x + self.ffn(self.norm2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int = 8,
                 hidden_size: int = 32, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.blocks = nn.Sequential(*[TransformerBlock(hidden_size, num_heads)
                                      for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids):
        batch_size, time_steps = ids.shape  # (B,T)
        if time_steps > self.max_seq_len:
            raise ValueError("输入超过模型允许的最大长度")
        positions = torch.arange(time_steps, device=ids.device)  # (T,)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.head(self.final_norm(self.blocks(x)))  # (B,T,V)


def main():
    torch.manual_seed(42)
    model = TinyGPT(vocab_size=10, max_seq_len=8)
    x = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])  # (B=2,T=4)
    y = torch.tensor([[2, 3, 4, 5], [3, 2, 1, 0]])  # 下一个 token 标签。
    logits = model(x)
    # 将 B*T 个位置分别看作一个 10 分类问题。
    loss = nn.CrossEntropyLoss()(logits.reshape(-1, 10), y.reshape(-1))
    loss.backward()
    print("X / y / logits：", tuple(x.shape), tuple(y.shape), tuple(logits.shape))
    print("损失：", loss.item())
    print("Embedding 收到梯度：", model.token_embedding.weight.grad is not None)


if __name__ == "__main__":
    main()
