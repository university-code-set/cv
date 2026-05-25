import os
from functools import lru_cache
from collections import defaultdict

import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


ROOT_DIR = './CUB_200_2011/CUB_200_2011'
IMAGES_ROOT_DIR = os.path.join(ROOT_DIR, 'images')


@lru_cache()
def parse_images_txt():
    id2image = {}
    image2id = {}
    for line in open(os.path.join(ROOT_DIR, 'images.txt'), 'r', encoding='utf8'):
        image_id, image_name = line.strip().split()
        image_id = int(image_id)
        id2image[image_id] = image_name
        image2id[image_name] = image_id
    return id2image, image2id


@lru_cache()
def parse_image_class_labels_txt():
    id2label = {}
    for line in open(os.path.join(ROOT_DIR, 'image_class_labels.txt'), 'r', encoding='utf8'):
        image_id, label = line.strip().split()
        image_id = int(image_id)
        id2label[image_id] = int(label)
    return id2label


@lru_cache()
def parse_bounding_boxes_txt():
    id2bbox = {}
    for line in open(os.path.join(ROOT_DIR, 'bounding_boxes.txt'), 'r', encoding='utf8'):
        image_id, x, y, w, h = line.strip().split()
        image_id = int(image_id)
        x, y, w, h = float(x), float(y), float(w), float(h)
        id2bbox[image_id] = (x, y, w, h)
    return id2bbox


@lru_cache()
def parse_train_test_split_txt():
    """
    :return: train_ids, val_ids, test_ids
    """
    train_ids = []
    test_ids = []
    for line in open(os.path.join(ROOT_DIR, 'train_test_split.txt'), 'r', encoding='utf8'):
        image_id, is_train = line.strip().split()
        image_id = int(image_id)
        is_train = int(is_train)
        if is_train:
            train_ids.append(image_id)
        else:
            test_ids.append(image_id)
    return train_ids, test_ids[:3056], test_ids[3056:]


@lru_cache()
def parse_image_attribute_labels_txt():
    id2attrs = defaultdict(list)
    for line in open(os.path.join(ROOT_DIR, 'attributes/image_attribute_labels.txt'), 'r'):
        image_id, attr_id, is_present, certainty, _ = line.strip().split(maxsplit=4)
        if int(is_present) == 1:
            id2attrs[int(image_id)].append((int(attr_id), int(certainty)))
    return id2attrs


@lru_cache()
def parse_part_locs_txt():
    id2parts = defaultdict(list)
    for line in open(os.path.join(ROOT_DIR, 'parts/part_locs.txt'), 'r'):
        image_id, part_id, x, y, visible = map(float, line.strip().split())
        id2parts[int(image_id)].append((int(part_id), x, y, int(visible)))
    return id2parts


def read_transform(image_path, x, y, w, h, transform):
    image = Image.open(image_path)
    image = image.convert('RGB')
    image = image.crop((x, y, x + w, y + h))
    return transform(image)


class Toolkit:
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomResizedCrop(448),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(512),
        transforms.CenterCrop(448),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    id2image, image2id = parse_images_txt()
    id2label = parse_image_class_labels_txt()
    id2bbox = parse_bounding_boxes_txt()
    id2attrs = parse_image_attribute_labels_txt()
    id2parts = parse_part_locs_txt()


class CUB200Dataset(Dataset):
    def __init__(self, image_ids, train_state=False):
        self.train_state = train_state
        self.image_ids = image_ids
        self.transform = Toolkit.train_transform if train_state else Toolkit.test_transform

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image_name = Toolkit.id2image[image_id]
        image_path = os.path.join(IMAGES_ROOT_DIR, image_name)
        x, y, w, h = Toolkit.id2bbox[image_id]
        image = read_transform(image_path, x, y, w, h, self.transform)
        label = Toolkit.id2label[image_id] - 1
        return image, label


if __name__ == '__main__':
    train_ids, val_ids, test_ids = parse_train_test_split_txt()
    train_dataset = CUB200Dataset(train_ids, train_state=True)
    train_dataloader = DataLoader(train_dataset, batch_size=16)
    for X_batch, y_batch in train_dataloader:
        print(y_batch)
