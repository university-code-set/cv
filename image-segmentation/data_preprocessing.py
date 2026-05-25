import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image


def read_class_colors(csv_path='./dataset/class_dict.csv'):
    df = pd.read_csv(csv_path)
    name_to_color = {}
    color_to_idx = {}

    for idx, row in df.iterrows():
        name = row['name']
        r, g, b = int(row['r']), int(row['g']), int(row['b'])
        name_to_color[name] = (r, g, b)
        color_to_idx[(r, g, b)] = idx

    return name_to_color, color_to_idx


class CamVidDataset(Dataset):
    def __init__(self, root_dir="./dataset", split='train', image_size=(448, 448), n_classes=11, transform=None):
        """
        Args:
            root_dir (string): 数据集根目录，包含 train/val/test 文件夹
            split (string): 'train', 'val' 或 'test'
            image_size (tuple): 输入图像的尺寸 (H, W)，默认 448x448
            n_classes (int): 类别数，默认 11
            transform (callable, optional): 是否进行数据增强
        """
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.n_classes = n_classes

        # 图像和标签路径
        self.image_dir = os.path.join(root_dir, split)
        self.label_dir = os.path.join(root_dir, f"{split}_labels")

        # 获取所有图像文件名（与标签文件名一一对应）
        self.image_files = sorted(os.listdir(self.image_dir))
        self.label_files = sorted(os.listdir(self.label_dir))

        # 默认转换操作
        self.transform = transform if transform else self._default_transform()

        # 加载颜色映射
        _, self.color_to_idx = read_class_colors()

    def _default_transform(self):
        """默认的训练变换"""
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        label_name = self.label_files[idx]

        img_path = os.path.join(self.image_dir, img_name)
        label_path = os.path.join(self.label_dir, label_name)

        # 读取图像
        image = Image.open(img_path).convert('RGB')

        # 读取标签图像并转为 numpy 数组
        label_img = Image.open(label_path).convert('RGB')
        label_np = np.array(label_img)

        # 调整尺寸
        image = image.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        label_np = Image.fromarray(label_np).resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        label_np = np.array(label_np)

        # 将 RGB 标签图转换为类别索引图
        h, w, _ = label_np.shape
        label_index = np.zeros((h, w), dtype=np.int64)

        for color, idx in self.color_to_idx.items():
            mask = np.all(label_np == color, axis=-1)
            label_index[mask] = idx

        # 转换为 tensor
        if self.transform:
            image = self.transform(image)

        label_tensor = torch.from_numpy(label_index).long()

        return image, label_tensor


if __name__ == "__main__":
    train_dataset = CamVidDataset()
    image, label = train_dataset[0]
    print(image.shape)
    print(label.shape)
    # torch.Size([3, 448, 448])
    # torch.Size([448, 448])
