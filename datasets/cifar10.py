import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def get_cifar10_loaders(batch_size=128, val_ratio=0.1):

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        )
    ])

    train_full = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    val_size = int(len(train_full) * val_ratio)
    train_size = len(train_full) - val_size

    train_set, val_set = random_split(
        train_full,
        [train_size, val_size]
    )

    test_set = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size
    )

    return train_loader, val_loader, test_loader