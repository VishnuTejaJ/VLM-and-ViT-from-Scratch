import torch

# Image and patch configuration (Flickr8k images, resized)
IMG_SIZE = 224
NUM_CHANNELS = 3
PATCH_SIZE = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

# Text configuration
MAX_SEQ_LEN = 40
# Placeholder; train.py overwrites this once the vocabulary is built/loaded
# and re-instantiates the models, since VOCAB_SIZE depends on the dataset.
VOCAB_SIZE = 5000

# Shared model architecture
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 3
MLP_HIDDEN_DIM = 256

# Decoder-specific
DECODER_LAYERS = 3
DECODER_HEADS = 4

# Contrastive loss configuration
INFONCE_TEMPERATURE = 0.07
SIGLIP_TEMPERATURE = 10.0
SIGLIP_BIAS = -10.0

# Loss weights for the combined training objective
LOSS_WEIGHT_INFONCE = 1.0
LOSS_WEIGHT_SIGLIP = 1.0
LOSS_WEIGHT_CAPTION = 1.0

# Training configuration
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
EPOCHS = 5

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Data paths
DATA_ROOT = "./data"
IMAGES_DIR = "./data/Images"
CAPTIONS_FILE = "./data/captions.txt"
CHECKPOINT_DIR = "./checkpoints"
CHECKPOINT_PATH = f"{CHECKPOINT_DIR}/vlm_best.pth"
VOCAB_PATH = "./vocab.pkl"
