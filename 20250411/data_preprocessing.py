import os
import random

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor, hflip, vflip


dataset_root = 'E:/MachineLearning/猫狗图像分类/dataset'
cat_dir = os.path.join(dataset_root, 'Cat')
dog_dir = os.path.join(dataset_root, 'Dog')


def load_data():
    """
    划分数据集 3 7 分
    :return: 训练集和测试集的图片名字
    """
    cats = list(map(lambda x: f'Cat_{x}', os.listdir(cat_dir)))
    dogs = list(map(lambda x: f'Dog_{x}', os.listdir(dog_dir)))
    cats_train, cats_test = train_test_split(cats, train_size=0.7, test_size=0.3, shuffle=True)
    dogs_train, dogs_test = train_test_split(dogs, train_size=0.7, test_size=0.3, shuffle=True)
    X_train = cats_train + dogs_train  # noqa
    X_test = cats_test + dogs_test  # noqa

    random.shuffle(X_test)
    random.shuffle(X_train)

    return X_train, X_test


def kind2tensor(kind):
    """
    通过名字将类别转换为张量
    :param kind: Cat / Dog
    :return: [0., 1.] / [1., 0.]
    """
    tensor = torch.zeros(2)
    if kind == 'Cat':
        tensor[0] = 1
    else:
        tensor[1] = 1
    return tensor


def random_horizontal_flip(tensor: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """
    将图片随机水平翻转
    tensor: 图片的 Tensor 对象，size(channels, height, width)
    p: 随机翻转的概率
    """
    if torch.rand(1) < p:
        return hflip(tensor)
    return tensor


def random_vertical_flip(tensor: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """
    随机垂直翻转
    tensor: 图片的 Tensor 对象，size(channels, height, width)
    p: 随机翻转的概率
    """
    if torch.rand(1) < p:
        return vflip(tensor)
    return tensor



def read_transform(
    image_path: str,
    vertical_flip_probability: float = 0,
    horizontal_flip_probability: float = 0
):
    image = Image.open(image_path)
    image = image.convert('RGB')  # 将每张图片转换为 RGB 格式
    image = image.resize((224, 224))  # 将每张图片变换至 224 x 224 大小
    t = to_tensor(image)  # 将每张图片转换为张量格式
    # 数据增强
    t = random_vertical_flip(t, vertical_flip_probability)
    t = random_horizontal_flip(t, horizontal_flip_probability)
    return t


class CatAndDogDataSet(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, item):
        name = self.names[item]
        kind, image_name = name.split('_')
        image_path = os.path.join(dataset_root, kind, image_name)
        x = read_transform(image_path, 0.4, 0.5)
        return x, kind2tensor(kind)


if __name__ == '__main__':
    X_train, X_test = load_data()
    # train_dataset = CatAndDogDataSet(X_train)
    test_dataset = CatAndDogDataSet(X_test)
    # train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=128, shuffle=True)
    for X_batch, y_batch in test_dataloader:
        print(X_batch.shape, y_batch.shape)
        break
