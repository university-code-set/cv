import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from sklearn.model_selection import train_test_split

from nn import SRCNN
from datapreprocessing import SRDataset


def calc_psnr_ssim(hr, sr):
    hr = hr.astype(np.float32) / 255.0
    sr = sr.astype(np.float32) / 255.0
    p = psnr(hr, sr, data_range=1.0)
    s = ssim(hr, sr, multichannel=False, channel_axis=None, data_range=1.0)
    return p, s


def bicubic_upscale(lr_img, scale=2):
    return cv2.resize(lr_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


dataset = SRDataset()
all_lr_patches, all_hr_patches = [], []

for lr, hr in dataset:
    all_lr_patches.extend(lr)
    all_hr_patches.extend(hr)

all_lr_patches = np.array(all_lr_patches)[..., np.newaxis].transpose(0, 3, 1, 2)
all_hr_patches = np.array(all_hr_patches)[..., np.newaxis].transpose(0, 3, 1, 2)

X_train, X_val, y_train, y_val = train_test_split(all_lr_patches, all_hr_patches, test_size=0.2, random_state=42)

train_dataset = torch.utils.data.TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)

train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# 模型、损失函数、优化器
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = "cpu"
model = SRCNN()
model.to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 训练循环
epochs = 10
for epoch in range(epochs):
    for images, targets in train_dataloader:
        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)
        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch + 1} / {epochs}], Loss: {loss.item():.4f}')


torch.save(model.state_dict(), "model.pth")

model.eval()
psnrs, ssims = [], []


for i in range(len(X_val)):
    # 将输入转为 float32 并归一化到 [0, 1]
    input_np = X_val[i].astype(np.float32) / 255.0
    input_tensor = torch.tensor(input_np[None], device=device)  # 添加 batch 维度

    target = y_val[i]

    output = model(input_tensor).cpu().detach().numpy()[0, 0]

    # 归一化到 [0, 255] 显示/保存用
    output = np.clip(output * 255, 0, 255).astype(np.uint8)
    target = np.clip(target[0] * 255, 0, 255).astype(np.uint8)

    p, s = calc_psnr_ssim(target, output)
    psnrs.append(p)
    ssims.append(s)

print(f"Avg PSNR: {np.mean(psnrs):.2f} dB")
print(f"Avg SSIM: {np.mean(ssims):.4f}")


# 存储 Bicubic 结果
bicubic_psnrs = []
bicubic_ssims = []

for i in range(len(X_val)):
    # 获取 LR 和 HR 图像
    lr = X_val[i, 0].copy()  # (17, 17)
    hr = y_val[i, 0].copy()  # (33, 33)

    # 归一化到 [0, 255] 并转为 uint8 类型用于插值
    lr_uint8 = np.clip(lr * 255, 0, 255).astype(np.uint8)
    hr_uint8 = np.clip(hr * 255, 0, 255).astype(np.uint8)

    # 双三次插值放大 ×2
    bicubic = cv2.resize(lr_uint8, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # 裁剪到 HR 图像大小（33x33）
    bicubic = bicubic[:hr_uint8.shape[0], :hr_uint8.shape[1]]

    # 计算 PSNR 和 SSIM
    p, s = calc_psnr_ssim(hr_uint8, bicubic)
    bicubic_psnrs.append(p)
    bicubic_ssims.append(s)

# 输出 Bicubic 平均指标
print(f"\n【Baseline: Bicubic】")
print(f"Avg PSNR: {np.mean(bicubic_psnrs):.2f} dB")
print(f"Avg SSIM: {np.mean(bicubic_ssims):.4f}")
