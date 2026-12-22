import torch
from torch import nn
from multihead_attention import MultiHeadCausalAttention

class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = MultiHeadCausalAttention(hidden_size=hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size)
        )

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class TinyDecoder(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, hidden_size: int = 16, num_heads: int = 4):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.block = TransformerBlock(hidden_size, num_heads)
        self.final_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids: torch.Tensor):
        batch_size, time_steps = ids.shape
        if time_steps > self.max_seq_len:
            raise ValueError("输入长度超过 max_seq_len")
        positions = torch.arange(time_steps, device=ids.device)

        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.block(x)
        return self.head(self.final_norm(x))