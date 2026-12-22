"""Class 5-1：手写最基本的 RNN 隐藏状态更新。

运行：/opt/sglang/bin/python manual_rnn_codex.py
这里的“手写”指用 PyTorch 张量运算写前向公式；梯度由 autograd 负责。
"""

import torch


def main():
    # B=1 条序列，T=3 个时间步，每步 D=2 个输入特征。
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], requires_grad=True)
    batch_size, time_steps, input_size = x.shape
    hidden_size = 2  # H：隐藏状态里有两个数。

    # 设成容易阅读的固定参数，避免随机初始化掩盖计算过程。
    w_xh = torch.tensor([[0.5, 0.0], [0.0, 0.5]])  # (D,H)
    w_hh = torch.tensor([[0.2, 0.0], [0.0, 0.2]])  # (H,H)
    bias = torch.zeros(hidden_size)                 # (H,)
    h = torch.zeros(batch_size, hidden_size)        # 初始状态 (B,H)

    outputs = []
    for t in range(time_steps):
        x_t = x[:, t, :]  # 从 (B,T,D) 中取出第 t 步，得到 (B,D)。
        # 当前状态 = tanh(当前输入的贡献 + 上一步状态的贡献 + 偏置)。
        h = torch.tanh(x_t @ w_xh + h @ w_hh + bias)  # (B,H)
        outputs.append(h)
        print(f"t={t}: x_t={x_t.detach().tolist()}  h_t={h.detach().tolist()}")

    # 列表里有 T 个 (B,H)，沿时间维拼成 (B,T,H)。
    all_states = torch.stack(outputs, dim=1)
    print("输入形状 (B,T,D)：", tuple(x.shape))
    print("全部状态形状 (B,T,H)：", tuple(all_states.shape))
    print("最终状态形状 (B,H)：", tuple(h.shape))

    # 最后一步依赖前面的输入：反向传播后检查第 0 步输入的梯度。
    # 这说明梯度可以沿时间方向从末尾传回开头（BPTT 的核心直觉）。
    h.sum().backward()
    print("第 0 步输入的梯度：", x.grad[:, 0, :])


if __name__ == "__main__":
    main()
