# Vision Transformer (ViT) on MNIST

This folder contains a clean, modular implementation of Vision Transformer (ViT) for image classification on the MNIST dataset.

## Architecture Overview

The Vision Transformer applies the transformer architecture to image classification by:

1. **Patch Embedding**: Splitting images into fixed-size patches and linearly embedding them
2. **Positional Encoding**: Adding learnable positional embeddings to retain spatial information
3. **Transformer Encoder**: Processing patches through multiple self-attention layers
4. **Classification Head**: Using the CLS token representation for final classification

## Project Structure

```
ViT/
├── config.py          # All hyperparameters and configuration
├── model.py           # ViT model components and architecture
├── dataset.py         # MNIST dataset loading and preprocessing
├── utils.py           # Helper functions for checkpointing and metrics
├── train.py           # Training script
├── inference.py       # Inference and visualization script
├── ViT.ipynb         # Original Jupyter notebook (reference)
└── README.md         # This file
```

## Model Configuration

- **Input Size**: 28×28 grayscale images (MNIST)
- **Patch Size**: 7×7 (resulting in 16 patches per image)
- **Embedding Dimension**: 32
- **Number of Attention Heads**: 4
- **Number of Transformer Layers**: 4
- **MLP Hidden Dimension**: 64
- **Number of Classes**: 10 (digits 0-9)

## Installation

Install the required dependencies:

```bash
pip install -r ../requirements.txt
```

## Usage

### Training

Train the model from scratch:

```bash
cd ViT
python train.py
```

The script will:

- Automatically download the MNIST dataset
- Train for 5 epochs (configurable in `config.py`)
- Save the best model checkpoint to `./checkpoints/vit_mnist_best.pth`
- Display training progress and validation accuracy

### Inference

Run inference on the trained model:

```bash
python inference.py
```

This will:

- Load the best checkpoint
- Evaluate on the validation set
- Display sample predictions with visualizations

## Performance

Based on the original notebook training:

- **Training Accuracy**: ~96% (after 5 epochs)
- **Validation Accuracy**: ~96%

The model shows steady improvement across epochs with minimal overfitting.

## Customization

You can modify hyperparameters in `config.py`:

```python
# Training configuration
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
EPOCHS = 5

# Model architecture
EMBED_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 4
```

## References

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
- Original implementation inspired by the ViT paper and adapted for MNIST
