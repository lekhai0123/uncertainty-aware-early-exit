import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def get_mnist_loaders(batch_size=128, val_ratio=0.1):
    transform = transforms.ToTensor()

    train_full = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    val_size = int(len(train_full) * val_ratio)
    train_size = len(train_full) - val_size

    train_set, val_set = random_split(train_full, [train_size, val_size])

    test_set = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    return train_loader, val_loader, test_loader