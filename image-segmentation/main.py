import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from utils import compute_miou, setup_seed
from nn import BiSeNetV2
from data_preprocessing import CamVidDataset


setup_seed(666)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 8
epochs = 50

train_dataset = CamVidDataset(split='train')
val_dataset = CamVidDataset(split='val')

train_dataloader = DataLoader(train_dataset, batch_size, True)
val_dataloader = DataLoader(val_dataset, batch_size)

model = BiSeNetV2()
model.load_state_dict(torch.load("./pretrained-models/bisenet_v2_city.pth"))
model.reset_num_classes(11)
model.to(device)

# 获取分组参数
wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = model.get_params()

# 设置优化器
optimizer = AdamW([
    {'params': wd_params},
    {'params': nowd_params, 'weight_decay': 0},
    {'params': lr_mul_wd_params, 'lr': 1e-3},
    {'params': lr_mul_nowd_params, 'lr': 1e-3, 'weight_decay': 0}
], lr=1e-3, weight_decay=5e-4)

# 损失函数
criterion = nn.CrossEntropyLoss(ignore_index=11)

train_losses = []
val_losses = []
train_mious = []
val_mious = []
best_miou = 0.68
with tqdm(range(epochs)) as bar:
    for _ in bar:
        model.train()
        train_loss = 0.0
        train_miou = 0.0

        # 训练阶段
        iter_times = 0
        for images, labels in train_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits, *aux_logits = model(images)
            loss = criterion(logits, labels)
            for aux_logit in aux_logits:
                loss += criterion(aux_logit, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # 计算 mIoU
            preds = logits.argmax(dim=1)
            miou = compute_miou(preds, labels)
            train_miou += miou
            iter_times += 1

        avg_train_loss = train_loss / iter_times
        avg_train_miou = train_miou / iter_times
        train_losses.append(avg_train_loss)
        train_mious.append(avg_train_miou)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_miou = 0.0

        with torch.no_grad():
            iter_times = 0
            for images, labels in val_dataloader:
                images = images.to(device)
                labels = labels.to(device)

                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                preds = logits.argmax(dim=1)
                miou = compute_miou(preds, labels)
                val_miou += miou
                iter_times += 1

        avg_val_loss = val_loss / iter_times
        avg_val_miou = val_miou / iter_times
        val_losses.append(avg_val_loss)
        val_mious.append(avg_val_miou)

        if avg_val_miou > best_miou:
            best_miou = avg_val_miou
            torch.save(model.state_dict(), f'./pretrained-models/bisenetv2_camvid_{best_miou:.4f}.pth')

        if os.path.exists("stop.txt"):
            break

        bar.set_postfix({"val_loss": round(avg_val_loss, 4), 'val_miou': round(avg_val_miou, 4)})


print(train_losses)
print(train_mious)
print(val_losses)
print(val_mious)
