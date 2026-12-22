"""Class 6-2：因果掩码让当前位置看不到未来 token。

运行：/opt/sglang/bin/python causal_mask_codex.py
这里用固定的小矩阵，便于直接观察被遮挡的权重变成 0。
"""

import math

import torch


def main():
    # B=1，T=4，d_k=d_v=2。这里直接给出 Q/K/V，集中观察掩码。
    q = torch.tensor([[[1., 0.], [0., 1.], [1., 1.], [2., 1.]]])
    k = q.clone()
    v = torch.tensor([[[10., 0.], [0., 20.], [30., 30.], [40., 40.]]])
    time_steps = q.size(1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (1,T,T)

    # mask[i,j] 为 True 表示第 i 个查询允许读取第 j 个键。
    # tril 只保留主对角线及其下方：j <= i。
    causal_mask = torch.ones(time_steps, time_steps, dtype=torch.bool).tril()
    masked_scores = scores.masked_fill(~causal_mask, float("-inf"))
    weights = torch.softmax(masked_scores, dim=-1)
    output = weights @ v  # (1,T,d_v)

    print("因果掩码（True=可看）：\n", causal_mask)
    print("掩码后的注意力权重：\n", weights[0])
    print("输出形状：", tuple(output.shape))
    print("第 0 个位置的输出：", output[0, 0])
    # 第 0 个位置只能看第 0 个值，所以它的输出恰好等于 v[0,0]。
    assert torch.allclose(output[0, 0], v[0, 0])
    assert bool((weights[0][~causal_mask] == 0).all())

    # 注意：因果掩码限制“未来位置”；padding mask 标记“补齐位置”；
    # 损失掩码决定哪些标签参与损失。三者解决的是不同问题。


if __name__ == "__main__":
    main()
