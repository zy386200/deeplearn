import math
import torch


def main():
    q = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]])
    k = q.clone()
    v = torch.tensor([[[10.0, 0.0], [0.0, 20.0], [30.0, 30.0], [40.0, 40.0]]])
    time_steps = q.size(1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))

    causal_mask = torch.ones(time_steps, time_steps, dtype=bool).tril()
    mask_scores = scores.masked_fill(~causal_mask, float("-inf"))
    weights = torch.softmax(mask_scores, dim=-1)
    output = weights @ v

    print("因果掩码（True=可看）：\n", causal_mask)
    print("掩码后的注意力权重：\n", weights[0])
    print("输出形状：", tuple(output.shape))
    print("第 0 个位置的输出：", output[0, 0])

    assert torch.allclose(output[0, 0], v[0, 0])
    assert bool((weights[0][~causal_mask] == 0).all())  # bool索引
    # .all() —— 所有元素都为 True 才返回 True


if __name__ == "__main__":
    main()
