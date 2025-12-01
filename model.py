import torch
import torch.nn as nn  # 构建神经网络
import torch.nn.functional as F

# print(torch.backends.mps.is_available())


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):  # 这里的代码会在创建 DoubleConv 对象时执行
        # DoubleConv 继承自 nn.Module
        # 必须初始化父类，才能使用 PyTorch 的功能
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            # 第一个卷积块：Conv2d + BatchNorm + ReLU
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # 第二个卷积块：Conv2d + BatchNorm + ReLU
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


from typing import Any


class UNET(nn.Module):

    def __init__(self, in_channels, out_channels, features=[64, 128, 256, 512]):
        super(UNET, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 下采样
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature
        # 上采样
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []  # 跳跃连接

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):  # 步长为2，因为每个block上包括2次操作
            # [转置卷积, 双卷积, 转置卷积, 双卷积, 转置卷积, 双卷积, ...]
            #   操作1    操作2   操作1    操作2   操作1    操作2
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]

            if x.shape != skip_connection.shape:  # 如果尺寸是奇数，上采样后尺寸与原来不一致，填充或裁剪
                x = F.interpolate(x, size=skip_connection.shape[2:], mode='bilinear', align_corners=False)

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        return self.final_conv(x)


def test():
    x = torch.randn((3, 1, 160, 160))  # 3批次，随机生成一个3通道，160x160的图像
    model = UNET(in_channels=1, out_channels=1)
    preds = model(x)
    assert preds.shape == x.shape


if __name__ == "__main__":
    test()
