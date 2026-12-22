import torch
from torch import nn

from data import SEQ_LEN, make_data
from model import TinyGPT

def evaluate(model, loader, device, loss_fn):
    model.eval() # model.eval() 把模型切换到评估模式。它主要会改变某些层的行为：
                 # Dropout：停止随机丢弃神经元。
                 #BatchNorm：使用训练期间累计的均值和方差，而不是当前 batch 的统计值。
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, logits.shape(-1)), y.reshape(-1))
            total_loss += loss.item() * y.numel
            # loss.item() 把只含一个数的 PyTorch 张量取成普通 Python 数值，方便累计和打印。
            # y.numel() 返回 y 中元素的总数。
            total_tokens += y.numel()
    return total_loss / total_tokens

def train_model(epochs=8):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    char_to_id, id_to_char, train_loader, valid_loader = make_data()
    model = TinyGPT(len(char_to_id), max_seq_len=SEQ_LEN, hidden_size=31, num_heads=4, num_layers=2)
    model = moodel.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits.reshape(-1,logits.shape(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # 这是梯度裁剪，用于防止一次反向传播产生的梯度过大，导致参数更新太猛。
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        
        train_loss = total_loss / total_tokens
        valid_loss = evaluate(model, valid_loader, device, loss_fn)
        print(f"epoch {epoch + 1:02d}/{epochs}: "
              f"训练损失={train_loss:.4f}, 验证损失={valid_loss:.4f}", flush=True)
    
    return model, char_to_id, id_to_char, device