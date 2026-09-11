import torch
import torch.nn.functional as F


def infonce_loss(image_embeds, text_embeds, temperature):
    """
    Symmetric InfoNCE / CLIP contrastive loss.

    Within a batch, the matching image-caption pair (same index) is the
    positive; every other pair in the batch is a negative. Computed in both
    directions (image->text and text->text) and averaged, as in CLIP.

    Args:
        image_embeds: L2-normalized image embeddings, (batch, dim)
        text_embeds:  L2-normalized text embeddings, (batch, dim)
        temperature: softmax temperature (lower = sharper distribution)
    """
    logits = image_embeds @ text_embeds.t() / temperature
    labels = torch.arange(logits.size(0), device=logits.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)

    return (loss_i2t + loss_t2i) / 2


def siglip_loss(image_embeds, text_embeds, temperature, bias):
    """
    SigLIP loss: treats every entry of the image-text similarity matrix as an
    independent binary classification (positive on the diagonal, negative
    everywhere else) via a sigmoid, instead of a batch-wide softmax. Unlike
    InfoNCE this doesn't need every other example in the batch to sum to 1,
    which is what lets SigLIP scale to much larger batches.

    Args:
        image_embeds: L2-normalized image embeddings, (batch, dim)
        text_embeds:  L2-normalized text embeddings, (batch, dim)
        temperature: learned/fixed logit scale
        bias: learned/fixed logit bias
    """
    n = image_embeds.size(0)
    logits = image_embeds @ text_embeds.t() * temperature + bias

    targets = 2 * torch.eye(n, device=logits.device) - 1  # +1 on diagonal, -1 off-diagonal
    loss = -F.logsigmoid(targets * logits).sum(dim=-1).mean()

    return loss
