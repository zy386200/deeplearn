import math
import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size 必须能被 num_heads 整除")
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor):
        batch_size, time_steps, hidden_size = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # b,t,h
        def split_head(tensor):
            # b,num_head,t,head_size
            return tensor.reshape(
                batch_size, time_steps, self.num_heads, self.head_size
            ).transpose(1, 2)

        q, k, v = map(split_head, (q, k, v))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_size)  # b,n,t,t

        mask = torch.ones(
            time_steps, time_steps, device=x.device, dtype=torch.bool
        ).tril()
        mask_scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(mask_scores, dim=-1)
        output = weights @ v  # b,n,t,head_size

        combined = output.transpose(1, 2).reshape(batch_size, time_steps, hidden_size)
        output = self.output_projection(combined)

        return output


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_head: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = MultiHeadAttention(hidden_size=hidden_size, num_heads=num_head)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TinyDecoder(nn.Module):
    def __init__(
        self, vocab_size: int, max_seq_len: int, hidden_size: int, num_head: int
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.block = TransformerBlock(hidden_size, num_head)
        self.final_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids: torch.Tensor):
        batch_size, time_steps = ids.shape
        if time_steps > self.max_seq_len:
            raise ValueError("输入长度超过 max_seq_len")

        positions = torch.arange(time_steps, device=ids.device)

        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.block(x)
        x = self.final_norm(x)
        x = self.head(x)

        return x
