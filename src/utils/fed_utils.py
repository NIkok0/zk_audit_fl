import time
import os
import string
import itertools
import shutil
import zipfile
import urllib.request
import numpy as np
import pandas
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from scipy.ndimage import rotate as scipyrotate
from tqdm import tqdm
from src.fl.models import *


def train_loop(device: str, dataloader, model, loss_fc, optimizer):
    size = len(dataloader.dataset)
    model.to(device)
    model.train()
    num_training_samples = 0
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        num_training_samples += y.shape[0]
        pred = model(X).to(device)
        loss = loss_fc(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if batch % 100 == 0:
            loss, current = loss.item(), batch * len(X)
            print(f'\t{get_time()} loss: {loss:>7f}  [{current:>5d}/{size:>5d}]')
    return num_training_samples


def test_loop(device: str, dataloader, model, loss_fc):
    model.eval()
    with torch.no_grad():
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0
        with torch.no_grad():
            for X, y in dataloader:
                X, y = X.to(device), y.to(device)
                pred = model(X).to(device)
                test_loss += loss_fc(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        test_loss /= num_batches
        correct /= size
    return correct, test_loss


def test_loop_with_logits(device: str, dataloader, model, loss_fc):
    with model.eval():
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0
        with torch.no_grad():
            for X, y in dataloader:
                X, y = X.to(device), y.to(device)
                pred = model(X).to(device)
                test_loss += loss_fc(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        test_loss /= num_batches
        correct /= size
    return correct, test_loss


def to_tensor(data_pairs: dict):
    data_pairs['x'] = torch.tensor(data_pairs['x'], dtype=torch.float32)
    data_pairs['y'] = torch.tensor(data_pairs['y'], dtype=torch.int64)


def _download_with_progress(url: str, dst_path: str):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with tqdm(
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
        miniters=1,
        desc=os.path.basename(dst_path),
    ) as pbar:
        last = [0]

        def _hook(block_num, block_size, total_size):
            if total_size > 0:
                pbar.total = total_size
            downloaded = block_num * block_size
            pbar.update(downloaded - last[0])
            last[0] = downloaded

        urllib.request.urlretrieve(url, dst_path, _hook)


def _ensure_tiny_imagenet_downloaded(data_path: str) -> str:
    tiny_root = os.path.join(data_path, 'tiny-imagenet-200')
    if os.path.isdir(tiny_root):
        return tiny_root
    os.makedirs(data_path, exist_ok=True)
    zip_path = os.path.join(data_path, 'tiny-imagenet-200.zip')
    if not os.path.isfile(zip_path):
        print(f'{get_time()} TinyImageNet archive not found, downloading...')
        _download_with_progress(
            'http://cs231n.stanford.edu/tiny-imagenet-200.zip', zip_path
        )
    print(f'{get_time()} Extracting TinyImageNet archive...')
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(data_path)
    if not os.path.isdir(tiny_root):
        raise RuntimeError(
            f'TinyImageNet extraction failed, missing directory: {tiny_root}'
        )
    return tiny_root


def _prepare_tiny_imagenet_val_split(tiny_root: str) -> str:
    val_root = os.path.join(tiny_root, 'val')
    marker_file = os.path.join(val_root, '.images_by_class_ready')
    val_images_by_class = os.path.join(val_root, 'images_by_class')
    if os.path.isfile(marker_file) and os.path.isdir(val_images_by_class):
        return val_images_by_class
    val_images = os.path.join(val_root, 'images')
    val_ann = os.path.join(val_root, 'val_annotations.txt')
    if not os.path.isfile(val_ann):
        raise RuntimeError(f'TinyImageNet validation annotation missing: {val_ann}')
    os.makedirs(val_images_by_class, exist_ok=True)
    with open(val_ann, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            img_name, wnid = parts[0], parts[1]
            src = os.path.join(val_images, img_name)
            dst_dir = os.path.join(val_images_by_class, wnid)
            dst = os.path.join(dst_dir, img_name)
            os.makedirs(dst_dir, exist_ok=True)
            if not os.path.isfile(dst):
                shutil.copy2(src, dst)
    with open(marker_file, 'w', encoding='utf-8') as f:
        f.write('ready\n')
    return val_images_by_class


def get_dataset(dataset, data_path):
    if dataset == 'MNIST':
        channel = 1
        im_size = (28, 28)
        num_classes = 10
        mean = [0.1307]
        std = [0.3081]
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        dst_train = datasets.MNIST(
            data_path, train=True, download=True, transform=transform
        )
        dst_test = datasets.MNIST(
            data_path, train=False, download=True, transform=transform
        )
        class_names = [str(c) for c in range(num_classes)]
    elif dataset == 'FashionMNIST':
        channel = 1
        im_size = (28, 28)
        num_classes = 10
        mean = [0.2861]
        std = [0.353]
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        dst_train = datasets.FashionMNIST(
            data_path, train=True, download=True, transform=transform
        )
        dst_test = datasets.FashionMNIST(
            data_path, train=False, download=True, transform=transform
        )
        class_names = dst_train.classes
    elif dataset == 'SVHN':
        channel = 3
        im_size = (32, 32)
        num_classes = 10
        mean = [0.4377, 0.4438, 0.4728]
        std = [0.198, 0.201, 0.197]
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        dst_train = datasets.SVHN(
            data_path, split='train', download=True, transform=transform
        )
        dst_test = datasets.SVHN(
            data_path, split='test', download=True, transform=transform
        )
        class_names = [str(c) for c in range(num_classes)]
    elif dataset == 'CIFAR10':
        channel = 3
        im_size = (32, 32)
        num_classes = 10
        mean = [0.4914, 0.4822, 0.4465]
        std = [0.2023, 0.1994, 0.201]
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        dst_train = datasets.CIFAR10(
            data_path, train=True, download=True, transform=transform
        )
        dst_test = datasets.CIFAR10(
            data_path, train=False, download=True, transform=transform
        )
        class_names = dst_train.classes
    elif dataset == 'CIFAR100':
        channel = 3
        im_size = (32, 32)
        num_classes = 100
        mean = [0.5071, 0.4866, 0.4409]
        std = [0.2673, 0.2564, 0.2762]
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        dst_train = datasets.CIFAR100(
            data_path, train=True, download=True, transform=transform
        )
        dst_test = datasets.CIFAR100(
            data_path, train=False, download=True, transform=transform
        )
        class_names = dst_train.classes
    elif dataset == 'TinyImageNet':
        channel = 3
        im_size = (64, 64)
        num_classes = 200
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        tiny_root = _ensure_tiny_imagenet_downloaded(data_path)
        val_images_by_class = _prepare_tiny_imagenet_val_split(tiny_root)
        train_dir = os.path.join(tiny_root, 'train')
        dst_train = datasets.ImageFolder(train_dir, transform=transform)
        dst_test = datasets.ImageFolder(val_images_by_class, transform=transform)
        class_names = dst_train.classes
    else:
        exit('unknown dataset: %s' % dataset)
    return channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test


class TensorDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images.detach().float()
        self.labels = labels.detach()

    def __getitem__(self, index):
        return self.images[index], self.labels[index]

    def __len__(self):
        return self.images.shape[0]


class GeneralNLPDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images.detach().int()
        self.labels = labels.detach()

    def __getitem__(self, index):
        return self.images[index], self.labels[index]

    def __len__(self):
        return self.images.shape[0]


def get_default_convnet_setting():
    net_width, net_depth, net_act, net_norm, net_pooling = (
        128,
        3,
        'relu',
        'instancenorm',
        'avgpooling',
    )
    return net_width, net_depth, net_act, net_norm, net_pooling


def get_time():
    return str(time.strftime('[%Y-%m-%d %H:%M:%S]', time.localtime()))


def organise_by_class(num_classes, dst_test, device):
    test_images = []
    test_labels = []
    test_indices_class = [[] for c in range(num_classes)]
    for i in range(len(dst_test)):
        img, lab = dst_test[i]
        test_images.append(img)
        test_labels.append(lab)
        test_indices_class[lab].append(i)
    test_images = torch.stack(test_images).to(device)
    test_labels = torch.tensor(test_labels, dtype=torch.long, device=device)
    return test_indices_class, test_images, test_labels
