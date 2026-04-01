import torch.nn as nn

class SimpleMLP(nn.Module):
    """第一版：全连接神经网络 (MLP)"""
    def __init__(self):
        super().__init__()
        # 将 28x28 的二维图像展平为 784 的一维向量
        self.flatten = nn.Flatten()
        # 定义网络层：输入 784 -> 隐藏层 128 -> 输出 10 (类别数)
        self.layers = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.layers(x)

class SimpleCNN(nn.Module):
    """第二版：简单的卷积神经网络 (CNN)"""
    def __init__(self):
        super().__init__()
        # 卷积特征提取部分
        self.features = nn.Sequential(
            # 输入: 1通道(灰度图), 输出: 16通道, 卷积核大小 3x3, 边缘填充 1
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            # 池化层：2x2 窗口，尺寸减半 (28x28 变成 14x14)
            nn.MaxPool2d(kernel_size=2),
            
            # 输入: 16通道, 输出: 32通道
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            # 池化层：尺寸再次减半 (14x14 变成 7x7)
            nn.MaxPool2d(kernel_size=2)
        )
        
        # 最后的分类层：由于经过了两次池化，此时的特征图尺寸为 7x7，深度为 32
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),  # 拍扁后接入一个 128 隐藏层的全连接
            nn.ReLU(),
            nn.Linear(128, 10)           # 输出 10 类别
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)