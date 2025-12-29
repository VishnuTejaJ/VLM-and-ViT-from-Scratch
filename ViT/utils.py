"""
Utility functions for model training, saving, and loading.
"""

import torch
import os
from config import CHECKPOINT_DIR, CHECKPOINT_PATH


def save_checkpoint(model, optimizer, epoch, loss, accuracy, filepath=CHECKPOINT_PATH):
    """
    Save model checkpoint.

    Args:
        model: PyTorch model to save
        optimizer: Optimizer state to save
        epoch (int): Current epoch number
        loss (float): Current loss value
        accuracy (float): Current accuracy value
        filepath (str): Path to save checkpoint
    """
    # Create checkpoint directory if it doesn't exist
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "accuracy": accuracy,
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer=None, filepath=CHECKPOINT_PATH):
    """
    Load model checkpoint.

    Args:
        model: PyTorch model to load weights into
        optimizer: Optional optimizer to load state into
        filepath (str): Path to checkpoint file

    Returns:
        tuple: (epoch, loss, accuracy) if checkpoint exists, else (0, 0, 0)
    """
    if not os.path.exists(filepath):
        print(f"No checkpoint found at {filepath}")
        return 0, 0, 0

    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    accuracy = checkpoint["accuracy"]

    print(f"Checkpoint loaded from {filepath} (Epoch {epoch})")
    return epoch, loss, accuracy


def calculate_accuracy(outputs, labels):
    """
    Calculate classification accuracy.

    Args:
        outputs: Model outputs (logits)
        labels: Ground truth labels

    Returns:
        float: Accuracy percentage
    """
    preds = outputs.argmax(dim=1)
    correct = (preds == labels).sum().item()
    accuracy = 100.0 * correct / labels.size(0)
    return accuracy
