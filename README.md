# Vision-Language Models (VLM) Project

A comprehensive machine learning project implementing Vision Transformer (ViT) and Vision-Language Models.

## Project Overview

This repository contains implementations of modern computer vision and vision-language models:

- **ViT (Vision Transformer)**: Complete implementation of Vision Transformer for image classification on MNIST
- **VLM (Vision-Language Model)**: [Coming Soon] Vision-language model implementation

## Repository Structure

```
VLM/
├── ViT/                    # Vision Transformer implementation
│   ├── config.py          # Configuration and hyperparameters
│   ├── model.py           # ViT model architecture
│   ├── dataset.py         # Data loading utilities
│   ├── utils.py           # Helper functions
│   ├── train.py           # Training script
│   ├── inference.py       # Inference script
│   ├── ViT.ipynb         # Original notebook
│   └── README.md         # ViT documentation
│
├── VLM/                   # Vision-Language Model (coming soon)
│   └── README.md         # VLM documentation
│
├── data/                  # Datasets (auto-downloaded)
│   └── MNIST/            # MNIST dataset
│
├── checkpoints/          # Model checkpoints (created during training)
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
└── README.md            # This file
```

## Getting Started

### Prerequisites

- Python 3.7+
- pip

### Installation

1. Clone the repository:

```bash
git clone <your-repo-url>
cd VLM
```

2. Create a virtual environment (recommended):

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Unix or MacOS
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Vision Transformer (ViT)

Train the ViT model on MNIST:

```bash
cd ViT
python train.py
```

Run inference:

```bash
python inference.py
```

For more details, see [ViT/README.md](ViT/README.md)

### Vision-Language Model (VLM)

Coming soon! This component will include multimodal learning capabilities.

## Features

### ViT Implementation

- ✅ Patch embedding with convolutional projection
- ✅ Multi-head self-attention mechanism
- ✅ Transformer encoder blocks with residual connections
- ✅ Learnable CLS token and positional embeddings
- ✅ Complete training pipeline with checkpointing
- ✅ Visualization of predictions

### VLM Implementation (Planned)

- ⏳ Vision encoder integration
- ⏳ Language model component
- ⏳ Cross-modal attention
- ⏳ Multi-task training

## Results

### Vision Transformer on MNIST

After 5 epochs of training:

- **Training Accuracy**: ~96%
- **Validation Accuracy**: ~96%

The model successfully learns to classify MNIST digits using only transformer-based architecture without convolutions (except for patch embedding).

## Project Components

### ViT Module

A clean, modular implementation of Vision Transformer:

- Separate files for model, data, training, and inference
- Well-documented code with type hints
- Configurable hyperparameters
- Checkpointing and model saving

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is available for educational purposes.

## Acknowledgments

- Vision Transformer paper: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- MNIST dataset: [Yann LeCun's website](http://yann.lecun.com/exdb/mnist/)

## Contact

For questions or feedback, please open an issue in the repository.

---

**Note**: This project is actively being developed. Check back for updates on the VLM component!
