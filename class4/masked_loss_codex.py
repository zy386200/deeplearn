"""第 4 阶段·练习 3：padding、attention mask 与损失掩码。"""

import torch
from torch import nn


def main():
    # 0 是 PAD。两条样本长度不同，补齐后都是 T=4。
    # input_ids 的形状为 (B=2,T=4)。
    input_ids = torch.tensor([[5, 7, 9, 0], [3, 8, 0, 0]])
    attention_mask = (input_ids != 0).long()
    print("input_ids：\n", input_ids)
    print("attention_mask：\n", attention_mask)
    # attention_mask 中 1 表示真实 token，0 表示 PAD。
    # 它告诉注意力层哪些输入位置是补齐位；它本身不会自动让损失忽略 PAD。

    # 每个输入位置对应下一个 token。最后一个真实 token 后的标签设为 -100，
    # 因为这里没有给出它后面的真实 token；PAD 位置也设为 -100。
    # PyTorch CrossEntropyLoss 的默认 ignore_index 是 -100。
    labels = torch.tensor([[7, 9, -100, -100], [8, -100, -100, -100]])
    print("labels：\n", labels)

    torch.manual_seed(42)
    vocab_size = 10
    logits = torch.randn(2, 4, vocab_size, requires_grad=True)  # (B,T,V)

    # 交叉熵要求类别 V 在第二维：(N,V,...)。
    # 将 B 和 T 展平成 B*T 个分类问题：(B*T,V) 对 (B*T,)。
    flat_logits = logits.reshape(-1, vocab_size)
    flat_labels = labels.reshape(-1)
    loss = nn.CrossEntropyLoss(ignore_index=-100)(flat_logits, flat_labels)
    loss.backward()
    print("参与损失的位置数：", int((labels != -100).sum()))
    print("损失：", loss.item())
    print("logits 梯度形状：", tuple(logits.grad.shape))
    print("被忽略位置的梯度是否为 0：", bool((logits.grad[labels == -100] == 0).all()))


if __name__ == "__main__":
    main()
