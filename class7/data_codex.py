"""Class 7-1：准备小型 GPT 的字符词表、训练集和验证集。

运行：/opt/sglang/bin/python data_codex.py
本例用人工排列的短文本检查流程；真实项目再换成更大的语料。
"""

import torch
from torch.utils.data import DataLoader, Dataset

SEQ_LEN = 8  # T：每条输入的 token 数；标签需要额外的第 T+1 个 token。
BATCH_SIZE = 16
TRAIN_TEXT = "春眠不觉晓，处处闻啼鸟。" * 30
# 使用相同字符、不同顺序，并与训练文本分开存放。这里故意制造分布差异，
# 方便看见验证损失可能比训练损失高；不将相邻重叠窗口跨集划分。
VALID_TEXT = "。鸟啼闻处处，晓觉不眠春" * 6


def build_vocab(train_text: str):
    chars = sorted(set(train_text))
    char_to_id = {char: i for i, char in enumerate(chars)}
    id_to_char = {i: char for char, i in char_to_id.items()}
    return char_to_id, id_to_char


class NextTokenDataset(Dataset):
    def __init__(self, text: str, char_to_id: dict[str, int], seq_len: int):
        self.ids = [char_to_id[char] for char in text]
        self.seq_len = seq_len
        if len(self.ids) <= seq_len:
            raise ValueError("文本长度必须至少为 T+1")

    def __len__(self):
        # 最后一个样本仍需留出 1 个 token 作为最后的标签。
        return len(self.ids) - self.seq_len

    def __getitem__(self, index):
        # 例如 [2,3,4,5]、T=3：X=[2,3,4]，y=[3,4,5]。
        # 两者形状均为 (T,)，y 在这里已经错开一次。
        x = torch.tensor(self.ids[index:index + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[index + 1:index + self.seq_len + 1], dtype=torch.long)
        return x, y


def make_data():
    char_to_id, id_to_char = build_vocab(TRAIN_TEXT)
    train_set = NextTokenDataset(TRAIN_TEXT, char_to_id, SEQ_LEN)
    valid_set = NextTokenDataset(VALID_TEXT, char_to_id, SEQ_LEN)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)
    return char_to_id, id_to_char, train_loader, valid_loader


def main():
    char_to_id, id_to_char, train_loader, valid_loader = make_data()
    train_x, train_y = next(iter(train_loader))
    valid_x, valid_y = next(iter(valid_loader))
    print("词表大小 V：", len(char_to_id))
    print("训练 / 验证样本数：", len(train_loader.dataset), len(valid_loader.dataset))
    print("训练批次 X/y：", tuple(train_x.shape), tuple(train_y.shape))
    print("验证批次 X/y：", tuple(valid_x.shape), tuple(valid_y.shape))
    print("第一条训练输入：", "".join(id_to_char[i] for i in train_x[0].tolist()))
    print("第一条训练标签：", "".join(id_to_char[i] for i in train_y[0].tolist()))
    # 用集合核对：完整的 (T+1) 窗口不在训练与验证之间重复。
    train_windows = {tuple(train_loader.dataset.ids[i:i + SEQ_LEN + 1])
                     for i in range(len(train_loader.dataset))}
    valid_windows = {tuple(valid_loader.dataset.ids[i:i + SEQ_LEN + 1])
                     for i in range(len(valid_loader.dataset))}
    print("两组窗口是否有重复：", bool(train_windows & valid_windows))
    assert not train_windows & valid_windows


if __name__ == "__main__":
    main()
