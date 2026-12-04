"""Compute CLIP image embeddings for the 16540 training and 200 test stimuli.

The target space is deliberately *not* an arbitrary CLIP variant: we use the
exact image encoder that IP-Adapter for SD-1.5 was trained against
(h94/IP-Adapter -> models/image_encoder, which is CLIP ViT-H/14 laion2B),
loaded through the same transformers class and preprocessor that diffusers uses
at generation time.

That equality is what makes the whole pipeline work end to end: an EEG latent
trained to land on these 1024-d embeddings can be handed straight to the frozen
diffusion model as `ip_adapter_image_embeds`, with no learned adapter in
between and no train/inference preprocessing mismatch.

Row i of the output bank is training image i in image_metadata.npy order, which
is exactly what the idx_*.npy files from data_prep.py index into.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from config import DATA_DIR, IP_ADAPTER_REPO, IP_IMAGE_ENCODER_SUBFOLDER, METADATA, \
    TEST_IMG_DIR, TRAIN_IMG_DIR


def image_paths():
    m = np.load(METADATA, allow_pickle=True).item()
    train = [TRAIN_IMG_DIR / c / f
             for c, f in zip(m["train_img_concepts"], m["train_img_files"])]
    test = [TEST_IMG_DIR / c / f
            for c, f in zip(m["test_img_concepts"], m["test_img_files"])]
    return train, test


def load_encoder(device):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    enc = CLIPVisionModelWithProjection.from_pretrained(
        IP_ADAPTER_REPO, subfolder=IP_IMAGE_ENCODER_SUBFOLDER,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    # Build the processor exactly the way diffusers' load_ip_adapter does
    # (CLIPImageProcessor(size=n, crop_size=n) with n from the encoder config),
    # so the embeddings we train against are produced by the identical
    # preprocessing that generation will use.
    sz = enc.config.image_size
    proc = CLIPImageProcessor(size=sz, crop_size=sz)
    return enc, proc


@torch.no_grad()
def encode(paths, enc, proc, device, batch_size=32, tag=""):
    dim = enc.config.projection_dim
    out = np.zeros((len(paths), dim), dtype=np.float32)
    for s in range(0, len(paths), batch_size):
        batch = paths[s:s + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch]
        px = proc(images=imgs, return_tensors="pt").pixel_values
        px = px.to(device, dtype=enc.dtype)
        out[s:s + len(batch)] = enc(px).image_embeds.float().cpu().numpy()
        if s % (batch_size * 50) == 0:
            print(f"  {tag} {s + len(batch)}/{len(paths)}", flush=True)
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc, proc = load_encoder(device)
    print(f"image encoder ready on {device}, dim={enc.config.projection_dim}")

    train_paths, test_paths = image_paths()
    for p in (train_paths[0], test_paths[0]):
        if not p.exists():
            raise FileNotFoundError(p)
    print(f"{len(train_paths)} training images, {len(test_paths)} test images")

    z = encode(test_paths, enc, proc, device, tag="test")
    np.save(DATA_DIR / "clip_test.npy", z)
    print("saved clip_test.npy", z.shape)

    z = encode(train_paths, enc, proc, device, tag="train")
    np.save(DATA_DIR / "clip_train.npy", z)
    print("saved clip_train.npy", z.shape)


if __name__ == "__main__":
    main()
