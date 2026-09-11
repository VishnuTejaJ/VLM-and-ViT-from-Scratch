"""
Inference for the from-scratch multimodal VLM.

  1. Greedy autoregressive caption generation for a given image.
  2. Image-text retrieval demo: ranks a handful of candidate captions by
     cosine similarity in the shared contrastive embedding space.

Usage:
    python inference.py --image data/Images/some.jpg \
        --candidates "a dog running on grass" "a man riding a bike" "a cat on a sofa"
"""

import argparse
import pickle

import torch
import torchvision.transforms as transforms
from PIL import Image

import config
from modelling_encoder import ImageEncoder, TextEncoder
from modelling_decoder import LanguageDecoder


def load_models(checkpoint_path, vocab_size, device):
    image_encoder = ImageEncoder().to(device)
    text_encoder = TextEncoder(vocab_size=vocab_size, max_seq_len=config.MAX_SEQ_LEN).to(device)
    decoder = LanguageDecoder(vocab_size=vocab_size, max_seq_len=config.MAX_SEQ_LEN).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    image_encoder.load_state_dict(checkpoint["image_encoder"])
    text_encoder.load_state_dict(checkpoint["text_encoder"])
    decoder.load_state_dict(checkpoint["decoder"])

    image_encoder.eval()
    text_encoder.eval()
    decoder.eval()
    return image_encoder, text_encoder, decoder


def load_image_tensor(image_path, device):
    transform = transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)


def generate_caption(image_tokens, decoder, vocab, device):
    sos_idx = vocab.stoi["<SOS>"]
    eos_idx = vocab.stoi["<EOS>"]
    token_ids = decoder.generate(image_tokens, sos_idx, eos_idx)

    words = [vocab.itos[t] for t in token_ids if t not in (eos_idx,)]
    return " ".join(words)


def rank_candidates(image_pooled, candidates, text_encoder, vocab, device):
    pad_idx = vocab.stoi["<PAD>"]
    scored = []
    for text in candidates:
        tokens = [vocab.stoi["<SOS>"]] + vocab.numericalize(text) + [vocab.stoi["<EOS>"]]
        tokens = torch.tensor([tokens], device=device)
        text_pooled = text_encoder(tokens, pad_idx=pad_idx)
        similarity = (image_pooled @ text_pooled.t()).item()
        scored.append((similarity, text))

    return sorted(scored, key=lambda x: x[0], reverse=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    parser.add_argument("--vocab", default=config.VOCAB_PATH)
    parser.add_argument("--candidates", nargs="*", default=None)
    args = parser.parse_args()

    device = config.DEVICE

    with open(args.vocab, "rb") as f:
        vocab = pickle.load(f)

    image_encoder, text_encoder, decoder = load_models(args.checkpoint, len(vocab), device)

    image_tensor = load_image_tensor(args.image, device)
    with torch.no_grad():
        image_tokens, image_pooled = image_encoder(image_tensor)
        caption = generate_caption(image_tokens, decoder, vocab, device)

        print(f"Generated caption: {caption}")

        if args.candidates:
            ranked = rank_candidates(image_pooled, args.candidates, text_encoder, vocab, device)
            print("\nRetrieval ranking (cosine similarity in shared embedding space):")
            for score, text in ranked:
                print(f"  {score:.4f}  {text}")


if __name__ == "__main__":
    main()
