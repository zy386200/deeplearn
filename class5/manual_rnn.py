import torch

def main():
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], requires_grad=True)
    batch_size, time_steps, input_size = x.shape
    hidden_size = 2

    w_xh = torch.tensor([[0.5, 0.0], [0.0, 0.5]])  # (D,H)
    w_hh = torch.tensor([[0.2, 0.0], [0.0, 0.2]])  # (H,H)
    bias = torch.zeros(hidden_size)                 # (H,)

    h = torch.zeros(batch_size, hidden_size)

    outputs = []
    for t in range(time_steps):
        x_t = x[:, t, :]
        print(f"x_t.shape: {x_t.shape}")
        h = torch.tanh(x_t @ w_xh + h @ w_hh + bias) # 广播机制
        outputs.append(h)
        print(f"t={t}: x_t={x_t.detach().tolist()}  h_t={h.detach().tolist()}")
# .detach() 的意思是：把一个张量从 PyTorch 的计算图中“剥离”出来，返回一个数值完全相同、但不再参与自动求导的新张量。
    all_states = torch.stack(outputs, dim=1)
# torch.stack 的作用是：把多个形状完全相同的张量，沿着一个新创建的维度“叠”在一起，拼成一个维度加 1 的大张量。
    print("输入形状 (B,T,D)：", tuple(x.shape))
    print("全部状态形状 (B,T,H)：", tuple(all_states.shape))
    print("最终状态形状 (B,H)：", tuple(h.shape))

    h.sum().backward()
    print("第 0 步输入的梯度：", x.grad[:, 0, :])


    
if __name__ == "__main__":
    main()
