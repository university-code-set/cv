import os
import cv2
import numpy as np
from torch.utils.data import Dataset


def rgb_to_ycbcr(img):
    # OpenCV 默认是 BGR，先转 RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_ycbcr = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    return img_ycbcr[:, :, 0]  # 返回 Y 通道


def extract_patches(hr_img, lr_img, patch_size=33, stride=14, scale=2):
    h, w = hr_img.shape
    patches_hr, patches_lr = [], []

    # 计算期望的 LR patch 大小（向上取整）
    patch_size_lr = (patch_size + scale - 1) // scale  # 等于 17

    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            hr_patch = hr_img[i:i+patch_size, j:j+patch_size]

            # 对应 LR 图像中的起始坐标
            i_lr = i // scale
            j_lr = j // scale

            # 截取 LR patch，并确保大小为 patch_size_lr × patch_size_lr
            lr_patch = lr_img[i_lr : i_lr + patch_size_lr,
                              j_lr : j_lr + patch_size_lr]

            # 如果裁剪出的 patch 尺寸不够，补零（padding）
            if lr_patch.shape != (patch_size_lr, patch_size_lr):
                pad_h = patch_size_lr - lr_patch.shape[0]
                pad_w = patch_size_lr - lr_patch.shape[1]
                lr_patch = np.pad(lr_patch, ((0, pad_h), (0, pad_w)), mode='constant')

            patches_hr.append(hr_patch)
            patches_lr.append(lr_patch)

    return np.array(patches_lr), np.array(patches_hr)


class SRDataset(Dataset):
    def __init__(self, root_dir='dataset/x2', patch_size=33, stride=14, scale=2):
        self.root_dir = root_dir
        self.patch_size = patch_size
        self.stride = stride
        self.scale = scale

        self.lr_dir = os.path.join(self.root_dir, 'lr')
        self.hr_dir = os.path.join(self.root_dir, 'hr')

        self.image_files = [f for f in os.listdir(self.lr_dir) if f.endswith('.png')]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        base_name = img_name[:7]  # 如 img_001

        lr_path = os.path.join(self.lr_dir, img_name)
        hr_path = os.path.join(self.hr_dir, f'{base_name}_SRF_{self.scale}_HR.png')

        lr_img = cv2.imread(lr_path, cv2.IMREAD_COLOR)
        hr_img = cv2.imread(hr_path, cv2.IMREAD_COLOR)

        lr_y = rgb_to_ycbcr(lr_img)
        hr_y = rgb_to_ycbcr(hr_img)

        lr_patches, hr_patches = extract_patches(hr_y, lr_y, self.patch_size, self.stride, self.scale)

        return lr_patches, hr_patches
