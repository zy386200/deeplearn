"""Class 7-3：训练与验证小型 GPT。

运行：/opt/sglang/bin/python train_codex.py
先看训练损失能否下降，再看独立验证文本的损失；两者含义不同。
"""

import torch
from torch import nn

from data_codex import SEQ_LEN, make_data
from model_codex import TinyGPT


def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            # loss 是这一批所有 token 的平均值；乘实际 token 数再汇总。
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    return total_loss / total_tokens


def train_model(epochs=8):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    char_to_id, id_to_char, train_loader, valid_loader = make_data()
    model = TinyGPT(vocab_size=len(char_to_id), max_seq_len=SEQ_LEN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)  # 两者均为 (B,T)。
            optimizer.zero_grad()
            logits = model(x)  # (B,T,V)。
            # Dataset 已经错开 y，这里不能再移一次标签。
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

        train_loss = total_loss / total_tokens
        valid_loss = evaluate(model, valid_loader, device, loss_fn)
        print(f"epoch {epoch + 1:02d}/{epochs}: "
              f"训练损失={train_loss:.4f}, 验证损失={valid_loss:.4f}", flush=True)

    # 这个小例子使用重复训练文本、反向排列的验证文本，分布差异很大。
    # 验证损失高是预期现象，不表示数据泄漏；真实项目需要合理独立语料。
    return model, char_to_id, id_to_char, device


if __name__ == "__main__":
    train_model()
