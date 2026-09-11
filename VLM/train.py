"""
Training script for the from-scratch multimodal VLM.

Jointly trains:
  - ImageEncoder + TextEncoder on a contrastive objective (InfoNCE + SigLIP),
    aligning image and caption embeddings in a shared space.
  - LanguageDecoder on a captioning objective (teacher-forced next-token
    cross-entropy), conditioned on the image encoder's patch tokens.

Usage:
    python train.py --epochs 1 --max-batches 20   # quick smoke test
    python train.py                                 # full run
"""

import argparse
import os
import pickle
import time

import torch
import torch.nn as nn
import torchvision.transforms as transforms

import config
from dataset import get_train_val_loaders
from modelling_encoder import ImageEncoder, TextEncoder
from modelling_decoder import LanguageDecoder
from losses import infonce_loss, siglip_loss


def build_models(vocab_size, device):
    image_encoder = ImageEncoder().to(device)
    text_encoder = TextEncoder(vocab_size=vocab_size, max_seq_len=config.MAX_SEQ_LEN).to(device)
    decoder = LanguageDecoder(vocab_size=vocab_size, max_seq_len=config.MAX_SEQ_LEN).to(device)
    return image_encoder, text_encoder, decoder


def run_batch(imgs, captions, image_encoder, text_encoder, decoder, ce_loss, pad_idx):
    image_tokens, image_pooled = image_encoder(imgs)
    text_pooled = text_encoder(captions, pad_idx=pad_idx)

    contrastive = (
        config.LOSS_WEIGHT_INFONCE
        * infonce_loss(image_pooled, text_pooled, config.INFONCE_TEMPERATURE)
        + config.LOSS_WEIGHT_SIGLIP
        * siglip_loss(image_pooled, text_pooled, config.SIGLIP_TEMPERATURE, config.SIGLIP_BIAS)
    )

    decoder_input = captions[:, :-1]
    decoder_target = captions[:, 1:]
    logits = decoder(decoder_input, image_tokens)
    caption = ce_loss(logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1))

    total = contrastive + config.LOSS_WEIGHT_CAPTION * caption
    return total, contrastive.item(), caption.item()


def evaluate(loader, image_encoder, text_encoder, decoder, ce_loss, pad_idx, device, max_batches=None):
    image_encoder.eval()
    text_encoder.eval()
    decoder.eval()

    total_loss, n = 0.0, 0
    with torch.no_grad():
        for i, (imgs, captions) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            imgs, captions = imgs.to(device), captions.to(device)
            loss, _, _ = run_batch(imgs, captions, image_encoder, text_encoder, decoder, ce_loss, pad_idx)
            total_loss += loss.item()
            n += 1

    image_encoder.train()
    text_encoder.train()
    decoder.train()
    return total_loss / max(n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--max-batches", type=int, default=None,
                         help="Cap batches per epoch (smoke-testing on a subset)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()

    device = config.DEVICE
    print(f"Device: {device}")

    transform = transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    train_loader, val_loader, dataset = get_train_val_loaders(
        root_folder=config.IMAGES_DIR,
        annotation_file=config.CAPTIONS_FILE,
        transform=transform,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
    )

    vocab = dataset.vocab
    vocab_size = len(vocab)
    pad_idx = vocab.stoi["<PAD>"]
    print(f"Vocab size: {vocab_size} | Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    with open(config.VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)

    image_encoder, text_encoder, decoder = build_models(vocab_size, device)
    ce_loss = nn.CrossEntropyLoss(ignore_index=pad_idx)

    params = (
        list(image_encoder.parameters())
        + list(text_encoder.parameters())
        + list(decoder.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=config.LEARNING_RATE)

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        start = time.time()
        running_loss = 0.0
        n_batches = 0

        for i, (imgs, captions) in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break

            imgs, captions = imgs.to(device), captions.to(device)

            optimizer.zero_grad()
            loss, contrastive_val, caption_val = run_batch(
                imgs, captions, image_encoder, text_encoder, decoder, ce_loss, pad_idx
            )
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

            if (i + 1) % args.log_every == 0:
                print(
                    f"epoch {epoch+1} batch {i+1}: "
                    f"total={loss.item():.4f} contrastive={contrastive_val:.4f} caption={caption_val:.4f}"
                )

        train_loss = running_loss / max(n_batches, 1)
        val_loss = evaluate(
            val_loader, image_encoder, text_encoder, decoder, ce_loss, pad_idx, device,
            max_batches=args.max_batches,
        )
        elapsed = time.time() - start
        print(
            f"epoch {epoch+1}/{args.epochs} done in {elapsed:.1f}s | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "image_encoder": image_encoder.state_dict(),
                    "text_encoder": text_encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "vocab_size": vocab_size,
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                },
                config.CHECKPOINT_PATH,
            )
            print(f"Saved checkpoint to {config.CHECKPOINT_PATH} (val_loss={val_loss:.4f})")


if __name__ == "__main__":
    main()
