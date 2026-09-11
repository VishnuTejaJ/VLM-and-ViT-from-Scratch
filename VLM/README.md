# Vision-Language Model (VLM) on Flickr8k

A from-scratch multimodal vision-language model: a patch-based ViT image
encoder and a transformer text encoder, trained jointly with contrastive
losses to align image and caption embeddings, plus a transformer language
decoder that generates captions conditioned on the image.

## Architecture

- **Image encoder** (`modelling_encoder.py: ImageEncoder`): splits the image
  into patches, embeds them with a strided convolution, prepends a learnable
  CLS token, adds learnable positional embeddings, and processes the sequence
  through stacked transformer encoder blocks. Returns both the full patch
  token sequence (used as decoder cross-attention memory) and a projected,
  L2-normalized CLS embedding (used for contrastive alignment).
- **Text encoder** (`modelling_encoder.py: TextEncoder`): embeds caption
  tokens, adds positional embeddings, runs the same transformer encoder
  blocks, then mean-pools over non-`<PAD>` tokens and projects to the shared
  embedding space. Captions are tokenized with a from-scratch regex tokenizer
  (`dataset.py: Vocabulary`) — no pretrained tokenizer/model dependency.
- **Language decoder** (`modelling_decoder.py: LanguageDecoder`): a stack of
  decoder blocks, each doing causal self-attention over the caption tokens
  generated so far, then cross-attention into the image encoder's patch
  tokens, then a feed-forward layer — standard image-captioning transformer
  decoder design.
- **Losses** (`losses.py`): `infonce_loss` (symmetric CLIP-style contrastive
  loss) and `siglip_loss` (sigmoid pairwise loss over the full similarity
  matrix), plus a standard cross-entropy captioning loss on the decoder's
  next-token predictions. `train.py` optimizes a weighted sum of all three.

## Data

`dataset.py` implements a `FlickrDataset` with a from-scratch `Vocabulary`
(regex tokenization, frequency-thresholded vocab building) and a
length-padding `collate_fn`. `download_flickr.py` pulls the Flickr8k dataset
from Kaggle (needs a `.env` file with `KAGGLE_API_TOKEN=<your token>`; see
[Kaggle's API docs](https://www.kaggle.com/docs/api)).

## Usage

```bash
pip install -r requirements.txt

python download_flickr.py          # downloads data/Images + data/captions.txt
python train.py --epochs 5         # full training run
python train.py --max-batches 20   # quick smoke test on a subset

python inference.py --image data/Images/<some_image>.jpg \
    --candidates "a dog running on grass" "a man riding a bike"
```

`train.py` saves the best checkpoint (by validation loss) to
`checkpoints/vlm_best.pth` and the vocabulary to `vocab.pkl`. `inference.py`
loads both to generate a caption for a given image and rank candidate
captions by cosine similarity in the shared contrastive embedding space.
