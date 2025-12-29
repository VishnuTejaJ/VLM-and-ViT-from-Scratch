"""
Inference and visualization script for Vision Transformer.
Loads a trained model and visualizes predictions on test images.
"""

import torch
import matplotlib.pyplot as plt
from model import VisionTransformer
from dataset import get_dataloaders
from utils import load_checkpoint
from config import DEVICE, CHECKPOINT_PATH


def visualize_predictions(model, val_loader, device, num_images=10):
    """
    Visualize model predictions on validation images.

    Args:
        model: Trained ViT model
        val_loader: Validation data loader
        device: Device to run inference on
        num_images (int): Number of images to visualize
    """
    model.eval()

    # Get a batch of images and labels
    images, labels = next(iter(val_loader))
    images, labels = images.to(device), labels.to(device)

    # Get predictions
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    # Move to CPU for plotting
    images = images.cpu()
    labels = labels.cpu()
    preds = preds.cpu()

    # Create plot
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    fig.suptitle("Vision Transformer Predictions on MNIST", fontsize=16)

    for i, ax in enumerate(axes.flat):
        if i >= num_images:
            break

        # Display image
        ax.imshow(images[i].squeeze(), cmap="gray")

        # Set title with true and predicted labels
        color = "green" if labels[i] == preds[i] else "red"
        ax.set_title(f"True: {labels[i]}, Pred: {preds[i]}", color=color)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def evaluate_model(model, val_loader, device):
    """
    Evaluate model performance on entire validation set.

    Args:
        model: Trained ViT model
        val_loader: Validation data loader
        device: Device to run inference on

    Returns:
        float: Overall accuracy on validation set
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

    accuracy = 100.0 * correct / total
    return accuracy


def main():
    """
    Main inference function.
    """
    print(f"Using device: {DEVICE}")

    # Initialize model
    model = VisionTransformer().to(DEVICE)

    # Load checkpoint
    print(f"Loading model from {CHECKPOINT_PATH}...")
    epoch, loss, accuracy = load_checkpoint(model, filepath=CHECKPOINT_PATH)

    if epoch == 0:
        print("No trained model found. Please train the model first using train.py")
        return

    # Get validation data loader
    print("Loading validation dataset...")
    _, val_loader = get_dataloaders()

    # Evaluate model
    print("\nEvaluating model on validation set...")
    val_accuracy = evaluate_model(model, val_loader, DEVICE)
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Visualize predictions
    print("\nVisualizing predictions...")
    visualize_predictions(model, val_loader, DEVICE, num_images=10)


if __name__ == "__main__":
    main()
