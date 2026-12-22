import torch
from torch import nn

def main():
    input_ids = torch.tensor([[5, 7, 9, 0],
                              [3, 8, 0, 0]])
    attention_mask = (input_ids != 0).long()

    print("input_ids：\n", input_ids)
    print("attention_mask：\n", attention_mask)

    labels = torch.tensor([[7, 9, -100, -100],
                           [8, -100, -100, -100]])

    print("labels：\n", labels)

    torch.manual_seed(42)

    vocab_size = 10
    logits = torch.randn(2, 4, vocab_size, requires_grad=True)

    flat_logits = logits.reshape(-1, vocab_size)
    flat_labels = labels.reshape(-1)

    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    loss = loss_fn(flat_logits, flat_labels)
    loss.backward()

    print("参与损失的位置数：", int((labels != -100).sum()))
    print("损失：", loss.item())
    print("logits 梯度形状：", tuple(logits.grad.shape))
    print("被忽略位置的梯度是否为 0：", bool((logits.grad[labels == -100] == 0).all()))

if __name__ == "__main__":
    main()
