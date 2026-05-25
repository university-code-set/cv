from torch.nn.modules.module import Module
from torch.nn.modules.conv import Conv2d
from torch.nn.modules.linear import Linear
from torch.nn.modules.pooling import MaxPool2d
from torch.nn.modules.activation import ReLU
from torchvision.models.resnet import ResNet, BasicBlock  # noqa


class CatAndDogNeuralNetwork(Module):
    """
    自定义猫狗识别神经网络
    """
    def __init__(self):
        super().__init__()
        self.conv1 = Conv2d(3, 8, kernel_size=3)
        self.conv2 = Conv2d(8, 16, kernel_size=3)
        self.conv3 = Conv2d(16, 32, kernel_size=3)
        self.fc1 = Linear(32 * 7 * 7, 256)
        self.fc2 = Linear(256, 2)
        self.relu = ReLU(inplace=True)
        self.max_pool = MaxPool2d(3)

    def forward(self, X):  # noqa:
        out = self.conv1(X)
        out = self.relu(out)
        out = self.max_pool(out)

        out = self.conv2(out)
        out = self.relu(out)
        out = self.max_pool(out)

        out = self.conv3(out)
        out = self.relu(out)
        out = self.max_pool(out)

        out = out.view(out.size(0), -1)

        out = self.fc1(out)
        out = self.relu(out)

        return self.fc2(out)


class ResNet18(ResNet):
    """
    原始 ResNet18 神经网络
    """

    def __init__(self):
        super().__init__(BasicBlock, [2, 2, 2, 2])
