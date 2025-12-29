"""
Configuration file for Vision Transformer (ViT) model.
Contains all hyperparameters and settings for training and inference.
"""

import torch

# Image and patch configuration
IMG_SIZE = 28
NUM_CHANNELS = 1
PATCH_SIZE = 7
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

# Model architecture
EMBED_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 4
MLP_HIDDEN_DIM = 64
NUM_CLASSES = 10

# Training configuration
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
EPOCHS = 5

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Data paths
DATA_ROOT = "./data"
CHECKPOINT_DIR = "./checkpoints"
CHECKPOINT_PATH = f"{CHECKPOINT_DIR}/vit_mnist_best.pth"
