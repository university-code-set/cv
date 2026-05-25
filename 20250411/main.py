import matplotlib.pyplot as plt
import torch
from torch.optim.adam import Adam
from torch.nn.modules.linear import Linear
from torch.nn.modules.container import Sequential
from torch.nn.modules.dropout import Dropout
from torch.nn.functional import softmax
from torch.nn.modules.loss import CrossEntropyLoss
from torchvision.models.mobilenetv2 import MobileNetV2
from tqdm import tqdm
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from data_preprocessing import CatAndDogDataSet, DataLoader, load_data
from nn import CatAndDogNeuralNetwork, ResNet18


X_train, X_test = load_data()
train_dataset = CatAndDogDataSet(X_train)
test_dataset = CatAndDogDataSet(X_test)
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=16)

learning_rate = 0.0001
epoch = 1
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# # 使用自定义模型
# model = CatAndDogNeuralNetwork()
# model.to(device)

# # 使用 ResNet18
# model = ResNet18()
# model.load_state_dict(torch.load('./pretrained-models/resnet18.pth'))
# new_fc = Linear(model.fc.in_features, 2)  # 修改分类层
# model.fc = new_fc
# model.to(device)

# MobileNetV2
model = MobileNetV2()
model.load_state_dict(torch.load('./pretrained-models/mobilenet_v2.pth'))
new_classifier = Sequential(
    Dropout(p=0.2),
    Linear(model.last_channel, 2),
)
model.classifier = new_classifier
model.to(device)

optimizer = Adam(model.parameters(), lr=learning_rate)
criterion = CrossEntropyLoss()

losses = []  # 每批训练的损失值
model.train()
with tqdm(range(epoch)) as tbar:
    for _ in tbar:
        curr_loss = 0
        for X_batch, y_batch in train_dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            output = model(X_batch)
            loss = criterion(output, y_batch)
            curr_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        losses.append(curr_loss)

model.eval()
trues = []
predictions = []
correct = 0
for X_batch, y_batch in test_dataloader:
    X_batch = X_batch.to(device)
    y_batch = y_batch.to(device)
    prediction = model(X_batch)
    prediction = softmax(prediction, dim=1)
    prediction = torch.argmax(prediction, dim=1)
    true = torch.argmax(y_batch, dim=1)
    trues.extend(true.cpu().numpy().tolist())
    predictions.extend(prediction.cpu().numpy().tolist())
    correct += (prediction == true).sum().item()


print(losses)
print(f'测试集准确率: {correct / len(test_dataset)}')
# 分类报告
print(classification_report(trues, predictions, target_names=['Cat', 'Dog']))
# 绘制损失曲线
plt.plot(losses)
plt.show()
# 绘制混淆矩阵
sns.heatmap(
    confusion_matrix(trues, predictions),
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Cat', 'Dog'],
    yticklabels=['Cat', 'Dog']
)
plt.show()
