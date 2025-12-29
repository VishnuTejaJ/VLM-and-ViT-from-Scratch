"""
Dataset loading and preprocessing utilities for ViT training.
Handles MNIST dataset download, transformation, and DataLoader creation.
"""

import torchvision
import torchvision.transforms as transforms
import torch.utils.data as dataloader
from config import BATCH_SIZE, DATA_ROOT


def get_data_transforms():
    """
    Get data transformation pipeline for MNIST dataset.

    Returns:
        transforms.Compose: Composition of transformations
    """
    return transforms.Compose([transforms.ToTensor()])


def get_datasets():
    """
    Download and load MNIST train and validation datasets.

    Returns:
        tuple: (train_dataset, val_dataset)
    """
    data_transform = get_data_transforms()

    train_dataset = torchvision.datasets.MNIST(
        root=DATA_ROOT, train=True, download=True, transform=data_transform
    )

    val_dataset = torchvision.datasets.MNIST(
        root=DATA_ROOT, train=False, download=True, transform=data_transform
    )

    return train_dataset, val_dataset


def get_dataloaders(batch_size=BATCH_SIZE):
    """
    Create DataLoaders for training and validation.

    Args:
        batch_size (int): Batch size for DataLoaders

    Returns:
        tuple: (train_loader, val_loader)
    """
    train_dataset, val_dataset = get_datasets()

    train_loader = dataloader.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    val_loader = dataloader.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader
