import torch
from torch.utils.data import DataLoader, Dataset

SEQ_LEN = 8
BATCH_SIZE = 16
TRAIN_TEXT = "春眠不觉晓，处处闻啼鸟。" * 30
VALID_TEXT = "。鸟啼闻处处，晓觉不眠春" * 6

def build_vocab(train_text: str):
    chars = sorted(set(train_text))
    char_to_id = {char: index for index, char in enumerate(chars)}
    id_to_char = {index: char for char, index in char_to_id.items()}
    return char_to_id, id_to_char

class NextTokenDataset(Dataset):
    def __init__(self, text: str, char_to_id: dict[str: int], seq_len: int):
        self.ids = [char_to_id[char] for char in text]
        self.seq_len = seq_len
        if len(self.ids) <= seq_len:
            raise ValueError("文本长度不够")

    def __len__(self):
        return len(self.ids) - self.seq_len

    def __getitem__(self, index):
        x = torch.tensor(self.ids[index: index + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[index + 1: index + self.seq_len + 1], dtype=torch.long)
        return x, y

def make_data():
    char_to_id, id_to_char = build_vocab(TRAIN_TEXT)
    train_set = NextTokenDataset(TRAIN_TEXT, char_to_id, SEQ_LEN)
    valid_set = NextTokenDataset(VALID_TEXT, char_to_id, SEQ_LEN)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)
    return char_to_id, id_to_char, train_loader, valid_loader

