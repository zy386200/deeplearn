import torch
from torch import nn

# 手动实现
def corr2d(image, kernel):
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


if __name__ == "__main__":
    main()