"""用双循环实现单通道二维互相关，并与 PyTorch Conv2d 对照。"""

import torch
from torch import nn


def corr2d(image, kernel):
    """计算二维张量的卷积层输出，步幅为 1，填充为 0。"""
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape
    out_height = image_height - kernel_height + 1
    out_width = image_width - kernel_width + 1
    output = image.new_zeros((out_height, out_width))

    for row in range(out_height):
        for col in range(out_width):
            window = image[row : row + kernel_height, col : col + kernel_width]
            products = window * kernel
            output[row, col] = products.sum()

    return output


def main():
    image = torch.tensor([[0., 1., 2.], [3., 4., 5.], [6., 7., 8.]])
    kernel = torch.tensor([[0., 1.], [2., 3.]])
    output = corr2d(image, kernel)

    print("Input image:")
    print(image)
    print("Kernel:")
    print(kernel)
    print("Loop result:")
    print(output)

    conv = nn.Conv2d(1, 1, kernel_size=2, stride=1, padding=0, bias=False)

    # Conv2d 的输入顺序是 (批次大小, 输入通道数, 高, 宽)。
    image_batch = image.reshape(1, 1, 3, 3)
    with torch.no_grad():
        # 用同一个卷积核覆盖 Conv2d 随机初始化的权重。
        conv.weight.copy_(kernel.reshape(1, 1, 2, 2))
        torch_output = conv(image_batch)[0, 0]

    print("PyTorch Conv2d result:")
    print(torch_output)
    torch.testing.assert_close(output, torch_output)
    print("The two results match.")


if __name__ == "__main__":
    main()
