"""第 4 阶段·练习 2：错位标签、文本 Dataset、DataLoader 和 Embedding。"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vocab_codex import build_vocab, encode

TEXT = "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。"
SEQ_LEN = 4  # T：模型一次读取 4 个 token
BATCH_SIZE = 2  # B：每批 2 条样本
EMBED_DIM = 8  # D：每个 token 用 8 个数表示


class NextTokenDataset(Dataset):
    def __init__(self, ids: list[int], seq_len: int):
        if seq_len < 1 or len(ids) <= seq_len:
            raise ValueError("需要至少 seq_len + 1 个 token")
        self.ids = ids
        self.seq_len = seq_len

    def __len__(self) -> int:
        # 最后一个窗口必须包含 T 个输入及其后面的 1 个标签。
        return len(self.ids) - self.seq_len

    def __getitem__(self, index: int):
        # 例如 IDs=[3,5,2,7,9]、T=4：X=[3,5,2,7]，y=[5,2,7,9]。
        # y 与 X 只错开一次；两个张量形状均为 (T,)。
        x = torch.tensor(self.ids[index:index + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[index + 1:index + self.seq_len + 1], dtype=torch.long)
        return x, y


def main():
    torch.manual_seed(42)
    char_to_id, id_to_char = build_vocab(TEXT)
    ids = encode(TEXT, char_to_id)
    dataset = NextTokenDataset(ids, SEQ_LEN)

    first_x, first_y = dataset[0]
    print("第一条输入：", "".join(id_to_char[i] for i in first_x.tolist()))
    print("第一条标签：", "".join(id_to_char[i] for i in first_y.tolist()))
    print("单条 X/y 形状：", tuple(first_x.shape), tuple(first_y.shape))
    print("样本条数：", len(dataset))

    # shuffle=False 便于核对窗口顺序；训练时可以按任务需要打乱。
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    batch_x, batch_y = next(iter(loader))
    print("一批 X/y 形状：", tuple(batch_x.shape), tuple(batch_y.shape))  # (B,T)

    embedding = nn.Embedding(num_embeddings=len(char_to_id), embedding_dim=EMBED_DIM)
    vectors = embedding(batch_x)
    print("Embedding 输出形状：", tuple(vectors.shape))  # (B,T,D)
    print("第 1 条样本第 1 个 token 的向量：", vectors[0, 0])

    # 词表预测头：每个位置的 D 维向量变成 V 个类别分数。
    # 这里只检查形状，随机初始化的模型还没有学会预测。
    head = nn.Linear(EMBED_DIM, len(char_to_id))
    logits = head(vectors)
    print("logits 形状：", tuple(logits.shape))  # (B,T,V)
    assert logits.shape[:2] == batch_y.shape


if __name__ == "__main__":
    main()
