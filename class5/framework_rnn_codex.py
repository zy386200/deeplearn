"""Class 5-2：用 nn.RNN 训练一个很小的字符语言模型。

运行：/opt/sglang/bin/python framework_rnn_codex.py
这个文件也提供后两个例子复用的数据、模型与训练函数。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# 重复的短文本能让小模型快速学到规律。它只是教学数据，不能证明泛化能力。
TEXT = "春眠不觉晓，处处闻啼鸟。" * 40
SEQ_LEN = 8
BATCH_SIZE = 16
EMBED_DIM = 16
HIDDEN_SIZE = 32

def build_vocab(text: str):
    chars = sorted(set(text))
    char_to_id = {char: index for index, char in enumerate(chars)}
    id_to_char = {index: char for char, index in char_to_id.items()}
    return char_to_id, id_to_char


class TextDataset(Dataset):
    def __init__(self, ids: list[int], seq_len: int):
        if len(ids) <= seq_len:
            raise ValueError("文本至少要有 seq_len + 1 个 token")
        self.ids = ids
        self.seq_len = seq_len

    def __len__(self):
        # 允许相邻窗口重叠，以便小数据练习有更多样本。
        return len(self.ids) - self.seq_len

    def __getitem__(self, index):
        # X=[a,b,c] 时 y=[b,c,d]，只错开一个 token。
        x = torch.tensor(self.ids[index:index + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[index + 1:index + self.seq_len + 1], dtype=torch.long)
        return x, y


class CharRNN(nn.Module):
    def __init__(self, vocab_size: int, kind: str = "RNN"):
        super().__init__()
        if kind not in {"RNN", "GRU", "LSTM"}:
            raise ValueError(f"不支持的循环层：{kind}")
        self.kind = kind
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        # batch_first=True 让输入和输出的前两维始终是 (B,T)。
        recurrent_class = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[kind]
        self.recurrent = recurrent_class(EMBED_DIM, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, ids: torch.Tensor, state=None):
        # ids: (B,T) -> vectors: (B,T,D)
        vectors = self.embedding(ids)
        # outputs: (B,T,H)；state 保存最后的隐藏状态。
        # LSTM 的 state 是 (h,c) 两个张量组成的元组。
        outputs, state = self.recurrent(vectors, state)
        logits = self.head(outputs)  # (B,T,V)：每个位置预测下一个字符。
        return logits, state


def make_data():
    char_to_id, id_to_char = build_vocab(TEXT)
    ids = [char_to_id[char] for char in TEXT]
    loader = DataLoader(TextDataset(ids, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=True)
    return char_to_id, id_to_char, loader


def train_model(kind="RNN", epochs=8):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    char_to_id, id_to_char, loader = make_data()
    model = CharRNN(len(char_to_id), kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    # 先看一个批次的形状。RNN/GRU 的 h 为 (层数,B,H)；
    # LSTM 还会有同形状的记忆状态 c。
    example_x, example_y = next(iter(loader))
    example_x = example_x.to(device)
    with torch.no_grad():
        example_logits, example_state = model(example_x)
    print(f"{kind}: X={tuple(example_x.shape)}, y={tuple(example_y.shape)}, "
          f"logits={tuple(example_logits.shape)}")
    if kind == "LSTM":
        h, c = example_state
        print("LSTM h/c：", tuple(h.shape), tuple(c.shape))
    else:
        print("隐藏状态 h：", tuple(example_state.shape))

    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        token_count = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            # 形状 (B,T,V) -> (B*T,V)；标签 (B,T) -> (B*T,)。
            # 标签已经在 Dataset 中错开，这里不能再错开一次。
            loss = loss_fn(logits.reshape(-1, len(char_to_id)), y.reshape(-1))
            loss.backward()
            # 限制过大的梯度；之后学习梯度爆炸时再深入。
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += loss.item() * y.numel()
            token_count += y.numel()
        print(f"{kind} epoch {epoch + 1}/{epochs}: 平均训练损失 {loss_sum / token_count:.4f}")

    # 此处每批都从零开始计算状态，没有跨批次传递，因此不需要 detach。
    return model, char_to_id, id_to_char, device


if __name__ == "__main__":
    train_model("RNN")
