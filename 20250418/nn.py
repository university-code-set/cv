import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import ResNet, Bottleneck  # noqa


class ResNet50(ResNet):
    def __init__(self, num_classes=1000):
        super().__init__(Bottleneck, [3, 4, 6, 3], num_classes)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation注意力模块"""

    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class PartLocalizationNet(nn.Module):
    """部件定位网络"""

    def __init__(self, in_channels, num_parts=4):
        super(PartLocalizationNet, self).__init__()
        self.num_parts = num_parts
        self.conv = nn.Conv2d(in_channels, num_parts, kernel_size=1)
        self.softmax = nn.Softmax2d()

    def forward(self, x):
        # 生成部件注意力图 (2,4,14,14)
        attention_maps = self.conv(x)
        attention_maps = self.softmax(attention_maps)

        # 提取部件特征 (每个部件通过注意力加权后池化)
        part_features = []
        for i in range(self.num_parts):
            attention_map = attention_maps[:, i:i + 1, :, :]  # (2,1,14,14)
            part_feature = x * attention_map  # (2,2048,14,14)
            part_feature = F.adaptive_avg_pool2d(part_feature, (1, 1))  # (2,2048,1,1)
            part_features.append(part_feature)

        part_features = torch.cat(part_features, dim=1)  # (2,8192,1,1)
        return part_features.view(part_features.size(0), -1), attention_maps


class FineGrainedResNet50(nn.Module):
    """完整的细粒度分类模型（修正维度后版本）"""

    def __init__(self, num_classes=200):
        super().__init__()

        # 1. 加载预训练ResNet50主干
        resnet = ResNet50()
        resnet.load_state_dict(torch.load('./pretrained-models/resnet50.pth'))
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # 移除avgpool和fc

        # 2. 向ResNet的Bottleneck中添加SE模块
        self._add_se_blocks()

        # 3. 多尺度特征融合金字塔
        self.pyramid_conv1 = nn.Conv2d(2048, 512, kernel_size=1)  # 处理layer4输出
        self.pyramid_conv2 = nn.Conv2d(1024, 512, kernel_size=1)  # 处理layer3输出
        self.pyramid_conv3 = nn.Conv2d(512, 512, kernel_size=1)  # 处理layer2输出

        # 4. 部件定位网络
        self.part_net = PartLocalizationNet(2048, num_parts=4)

        # 5. 分类头（修正后的维度计算）
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048 + 2048 + 512, num_classes)  # 全局+部件+多尺度

    def _add_se_blocks(self):
        """向ResNet的Bottleneck块中插入SE模块"""
        for layer in [self.backbone[5], self.backbone[6], self.backbone[7]]:  # layer2-4
            for block in layer:
                block.se = SEBlock(block.conv3.out_channels)
                # 重写forward以包含SE模块
                block.forward = self._make_se_forward(block)

    def _make_se_forward(self, block):
        """为Bottleneck块生成新的forward函数（包含SE）"""

        def forward(*inputs):
            x = inputs[0]
            identity = x

            out = block.conv1(x)
            out = block.bn1(out)
            out = block.relu(out)

            out = block.conv2(out)
            out = block.bn2(out)
            out = block.relu(out)

            out = block.conv3(out)
            out = block.bn3(out)

            # 插入SE模块
            out = block.se(out)

            if block.downsample is not None:
                identity = block.downsample(x)

            out += identity
            out = block.relu(out)
            return out

        return forward

    def forward(self, x):
        # 1. 主干网络前向传播
        x = self.backbone[0](x)  # conv1  (2,64,224,224)
        x = self.backbone[1](x)  # bn1
        x = self.backbone[2](x)  # relu
        x = self.backbone[3](x)  # maxpool (2,64,112,112)

        c2 = self.backbone[4](x)  # layer1 (2,256,56,56)
        c3 = self.backbone[5](c2)  # layer2 (2,512,28,28)
        c4 = self.backbone[6](c3)  # layer3 (2,1024,14,14)
        c5 = self.backbone[7](c4)  # layer4 (2,2048,7,7)

        # 2. 多尺度特征融合
        p5 = self.pyramid_conv1(c5)  # (2,512,7,7)
        p4 = self.pyramid_conv2(c4)  # (2,512,14,14)
        p3 = self.pyramid_conv3(c3)  # (2,512,28,28)

        # 自顶向下路径（带跳跃连接）
        p4 = p4 + F.interpolate(p5, size=p4.shape[2:], mode='bilinear', align_corners=False)
        p3 = p3 + F.interpolate(p4, size=p3.shape[2:], mode='bilinear', align_corners=False)

        # 多尺度特征全局池化 (2,512)
        pyramid_feature = F.adaptive_avg_pool2d(p3, (1, 1)).view(p3.size(0), -1)

        # 3. 部件特征提取
        part_features, attention_maps = self.part_net(c5)  # (2,8192), (2,4,7,7)

        # 修正部件特征维度：将4个2048维特征取平均 → (2,2048)
        part_features = part_features.view(part_features.size(0), 4, -1)  # (2,4,2048)
        part_features = torch.mean(part_features, dim=1)  # (2,2048)

        # 4. 全局特征 (2,2048)
        global_feature = self.global_pool(c5).view(c5.size(0), -1)

        # 5. 特征融合 (2048 + 2048 + 512 = 4608)
        combined_feature = torch.cat([global_feature, part_features, pyramid_feature], dim=1)

        # 6. 分类输出 (2,200)
        out = self.fc(combined_feature)

        return out, attention_maps


if __name__ == "__main__":
    model = FineGrainedResNet50()
    x = torch.rand((2, 3, 448, 448))  # 输入尺寸
    outputs, attention = model(x)
    print(outputs)
    print("输出维度:", outputs.shape)
    print("注意力图维度:", attention.shape)
