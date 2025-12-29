"""
Training script for Vision Transformer on MNIST dataset.
Run this script to train the ViT model from scratch or resume from a checkpoint.
"""

import torch
import torch.nn as nn
from model import VisionTransformer
from dataset import get_dataloaders
from utils import save_checkpoint, calculate_accuracy
from config import DEVICE, LEARNING_RATE, EPOCHS


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Train the model for one epoch.

    Args:
        model: ViT model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on (cuda/cpu)
        epoch (int): Current epoch number

    Returns:
        tuple: (average_loss, average_accuracy)
    """
    model.train()
    total_loss = 0
    correct_epoch = 0
    total_epoch = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Calculate statistics
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct = (preds == labels).sum().item()
        accuracy = 100.0 * correct / labels.size(0)

        correct_epoch += correct
        total_epoch += labels.size(0)

        # Print progress every 100 batches
        if batch_idx % 100 == 0:
            print(
                f"Batch {batch_idx+1:3d}: Loss = {loss.item():.4f}, Acc = {accuracy:.2f}%"
            )

    epoch_loss = total_loss
    epoch_acc = 100.0 * correct_epoch / total_epoch
    print(
        f"-----Epoch {epoch+1:3d}: Loss = {epoch_loss:.4f}, Acc = {epoch_acc:.2f}%----"
    )

    return epoch_loss, epoch_acc


def validate(model, val_loader, device):
    """
    Validate the model on validation set.

    Args:
        model: ViT model
        val_loader: Validation data loader
        device: Device to validate on (cuda/cpu)

    Returns:
        float: Validation accuracy
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = 100.0 * correct / total
    print(f"Validation Accuracy: {val_acc:.2f}%")

    return val_acc


def main():
    """
    Main training function.
    """
    print(f"Using device: {DEVICE}")

    # Initialize model, optimizer, and loss function
    model = VisionTransformer().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # Get data loaders
    print("Loading datasets...")
    train_loader, val_loader = get_dataloaders()
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Training loop
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # Train for one epoch
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, DEVICE, epoch
        )

        # Validate
        val_acc = validate(model, val_loader, DEVICE)

        # Save checkpoint if best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, train_loss, val_acc)
            print(f"New best model saved with validation accuracy: {val_acc:.2f}%")

    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
