import random

import torch
import numpy as np


# def compute_miou(preds, labels, num_classes=11, ignore_index=11):
#     ious = []
#     preds = preds.cpu().numpy()
#     labels = labels.cpu().numpy()

#     for cls in range(num_classes):
#         if cls == ignore_index:
#             continue
#         pred_inds = preds == cls
#         target_inds = labels == cls
#         intersection = np.logical_and(pred_inds, target_inds).sum()
#         union = np.logical_or(pred_inds, target_inds).sum()
#         if union == 0:
#             ious.append(float('nan'))
#         else:
#             ious.append(intersection / union)
#     return np.nanmean(ious)


def compute_miou(preds, labels, num_classes=11, ignore_index=11):
    ious = []
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    mask = (labels != ignore_index)  # 创建掩码，排除忽略区域

    for cls in range(num_classes):
        pred_inds = (preds == cls) & mask  # 仅考虑非忽略区域
        target_inds = (labels == cls) & mask
        intersection = np.logical_and(pred_inds, target_inds).sum()
        union = np.logical_or(pred_inds, target_inds).sum()
        
        if union == 0:
            ious.append(float('nan'))  # 忽略无交集的类别
        else:
            ious.append(intersection / union)
    
    return np.nanmean(ious)  # 忽略nan值计算均值


def setup_seed(seed):
    """固定随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
