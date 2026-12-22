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
        batch_size, time_steps, hidden_size = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(tensor):
            return tensor.reshape(batch_size, time_steps, self.num_heads, self.head_size).transpose(1, 2)
            # batch_size, self.num_heads, time_steps, self.head_size

        q, k, v = map(split_heads, (q, k, v))
        scores = q @ k.transpose(-1, -2) / math.sqrt(head_size)
        mask = torch.ones(time_steps, time_steps, dtype=torch.bool, device=x.device).tril()
        # tril() 会保留矩阵的下三角（包括对角线），把上三角设为 0；对于布尔张量，就是设为 False。
        scores = scores.masked_fill(~mask, float("-inf"))
        weight = torch.softmax(scores, dim=-1)
        values = weight @ V
        # batch_size, self.num_heads, time_steps, self.head_size
        combined = values.transpose(1, 2).contiguous().reshape(batch_size, time_steps, hidden_size)
        # .contiguous() 会让张量的数据按当前维度顺序连续存放在内存中。如果本来就连续，通常不会复制数据；如果不连续，就会创建一份连续的副本。
        return self.projection(combined)

class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = CausalSelfAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(nn.Linear(hidden_size, 4 * hidden_size),
                                nn.GELU(), nn.Linear(4 * hidden_size, hidden_size))

    def forward(self, x): # 残差链接
        x = x + self.attention(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int = 8, hidden_size: int = 32, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.blocks = nn.Sequential(*[TransformerBlock(hidden_size, num_heads) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids):
        batch_size, time_steps = ids.shape
        if time_steps > self.max_seq_len:
            raise ValueError("输入超过模型允许的最大长度")
        positions = torch.arange(time_steps, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions) # 这里用到了广播机制
        return self.head(self.final_norm(self.blocks(x)))