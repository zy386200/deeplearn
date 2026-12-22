import torch
from torch import nn

# 形状：(批次=2, 通道=2, 高=1, 宽=1)
x = torch.tensor([
    [[[1.0]], [[10.0]]],  # 第 1 张图：通道 0 是 1，通道 1 是 10
    [[[3.0]], [[14.0]]],  # 第 2 张图：通道 0 是 3，通道 1 是 14
])

# 2 表示输入有 2 个通道
# affine=False：暂时不使用额外的缩放、平移参数
# momentum=1.0：让记录的统计值直接采用这一个批次的值，方便观察
bn = nn.BatchNorm2d(2, affine=False, momentum=1.0)

bn.train()
train_output = bn(x)

print("输入形状：", x.shape)
print("训练模式输出：", train_output.flatten())
print("记录的均值：", bn.running_mean)
print("记录的方差：", bn.running_var)

bn.eval()
eval_output = bn(x)
print("评估模式输出：", eval_output.flatten())