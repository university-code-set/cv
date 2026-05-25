import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from data_preprocessing import CamVidDataset
from nn import BiSeNetV2
from utils import compute_miou


model = BiSeNetV2(11)
model.load_state_dict(torch.load("./pretrained-models/bisenetv2_camvid_0.7175.pth"))
model.eval()

test_dataset = CamVidDataset(split='test')
# test_dataloader = DataLoader(test_dataset, batch_size=8)

# criterion = CrossEntropyLoss(ignore_index=11)

# val_loss = 0
# val_miou = 0
# with torch.no_grad():
#     iter_times = 0
#     for images, labels in test_dataloader:
#         logits = model(images)
#         loss = criterion(logits, labels)
#         val_loss += loss.item()

#         preds = logits.argmax(dim=1)
#         miou = compute_miou(preds, labels)
#         val_miou += miou
#         iter_times += 1

# avg_val_loss = val_loss / iter_times
# avg_val_miou = val_miou / iter_times
# print(f"Test Loss: {avg_val_loss:.4f}, Test MIoU: {avg_val_miou:.4f}")

with torch.no_grad():
    images, labels = test_dataset[90]
    images = images.reshape(1, 3, 448, 448)
    labels = labels.reshape(1, 448, 448)
    logits = model(images)
    preds = logits.argmax(dim=1).cpu().numpy()

plt.subplot(1, 3, 1)
plt.imshow(images[0].cpu().permute(1, 2, 0).numpy())
plt.title('Image')

plt.subplot(1, 3, 2)
plt.imshow(preds[0])
plt.title('Pred')

plt.subplot(1, 3, 3)
plt.imshow(labels[0])
plt.title('Label')
plt.show()
