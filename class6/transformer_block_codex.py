"""Class 6-4：位置嵌入 + 多头因果注意力 + 残差 + LayerNorm + FFN。

运行：/opt/sglang/bin/python transformer_block_codex.py
这是一个小型 decoder-only 模型的前向骨架；class7 再写完整训练与生成。
"""

import torch
from torch import nn

from multihead_attention_codex import MultiHeadCausalAttention


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = MultiHeadCausalAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size), nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor):
        # Pre-Norm：先归一化再计算分支；相加前两侧都是 (B,T,C)。
        x = x + self.attention(self.norm1(x))  # 第一条残差连接。
        x = x + self.ffn(self.norm2(x))        # 第二条残差连接。
        return x


class TinyDecoder(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int,
                 hidden_size: int = 16, num_heads: int = 4):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.block = TransformerBlock(hidden_size, num_heads)
        self.final_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids: torch.Tensor):
        batch_size, time_steps = ids.shape  # (B,T)
        if time_steps > self.max_seq_len:
            raise ValueError("输入长度超过 max_seq_len")
        positions = torch.arange(time_steps, device=ids.device)  # (T,)
        # (B,T,C) + (T,C)：位置向量沿 B 维广播。
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.block(x)
        return self.head(self.final_norm(x))  # (B,T,V)


def main():
    torch.manual_seed(42)
    model = TinyDecoder(vocab_size=10, max_seq_len=8)
    model.eval()  # 比较同一模型的输出，避免训练阶段的随机行为。
    original = torch.tensor([[1, 2, 3, 4]])
    changed_later = torch.tensor([[1, 2, 3, 9]])
    with torch.no_grad():
        out1 = model(original)
        out2 = model(changed_later)
    print("输入形状：", tuple(original.shape))
    print("输出 logits 形状：", tuple(out1.shape))
    print("前三个位置保持不变：", torch.allclose(out1[:, :3], out2[:, :3], atol=1e-6))
    print("第四个位置发生变化：", not torch.allclose(out1[:, 3], out2[:, 3]))
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-6)

    # 再检查训练时的梯度链路。标签只错开一次：1,2,3,4 -> 2,3,4,5。
    model.train()
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[2, 3, 4, 5]])
    logits = model(ids)
    loss = nn.CrossEntropyLoss()(logits.reshape(-1, 10), labels.reshape(-1))
    loss.backward()
    print("损失：", round(loss.item(), 4))
    print("token embedding 有梯度：", model.token_embedding.weight.grad is not None)


if __name__ == "__main__":
    main()
