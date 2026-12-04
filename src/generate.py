"""Generate images from EEG latents with a frozen SD-1.5 + IP-Adapter stack.

Nothing here is trained. The EEG encoder has already learned to land on the
CLIP ViT-H/14 image-embedding that IP-Adapter consumes, so generation is just:

    z_eeg  ->  (rescale to CLIP norm)  ->  ip_adapter_image_embeds  ->  SD-1.5

One scaling detail that matters. The encoder is trained with InfoNCE + MSE on
L2-normalised vectors, so z_eeg carries direction but not magnitude, while
IP-Adapter expects embeddings at the natural CLIP scale. We therefore renormalise
z_eeg to the mean L2 norm of the real training embeddings. Skipping this yields
washed-out, low-contrast samples.

The exact tensor layout diffusers wants for `ip_adapter_image_embeds` has moved
between releases, so we probe it at runtime from the installed pipeline rather
than hard-coding a shape.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image

from config import (DATA_DIR, GEN_DIR, IP_ADAPTER_REPO, IP_ADAPTER_WEIGHT,
                    IP_ADAPTER_WEIGHT_SUBFOLDER, LEGACY_HF_CACHE, RUN_DIR,
                    SD_MODEL, SD_MODEL_CACHED_ALIAS)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _from_pretrained(cls, **kw):
    """Prefer an already-cached copy of SD-1.5 over a 4 GB re-download.

    Tried in order: the old `runwayml` id in the active cache, the same id in
    the default per-user cache (HF_HOME is redirected on this machine), then a
    fresh download of the `sd-legacy` mirror.
    """
    attempts = [
        dict(pretrained_model_name_or_path=SD_MODEL_CACHED_ALIAS, local_files_only=True),
        dict(pretrained_model_name_or_path=SD_MODEL_CACHED_ALIAS, local_files_only=True,
             cache_dir=str(LEGACY_HF_CACHE)),
        dict(pretrained_model_name_or_path=SD_MODEL),
    ]
    last = None
    for a in attempts:
        if a.get("cache_dir") and not LEGACY_HF_CACHE.exists():
            continue
        try:
            return cls.from_pretrained(**a, **kw)
        except Exception as e:
            last = e
    raise RuntimeError(f"could not load Stable Diffusion 1.5: {last}")


def load_pipeline(ip_scale: float = 1.0):
    from diffusers import StableDiffusionPipeline, DDIMScheduler

    pipe = _from_pretrained(
        StableDiffusionPipeline,
        torch_dtype=torch.float16 if DEV == "cuda" else torch.float32,
        safety_checker=None, requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.load_ip_adapter(IP_ADAPTER_REPO,
                         subfolder=IP_ADAPTER_WEIGHT_SUBFOLDER,
                         weight_name=IP_ADAPTER_WEIGHT)
    pipe.set_ip_adapter_scale(ip_scale)
    pipe = pipe.to(DEV)
    pipe.set_progress_bar_config(disable=True)
    if DEV == "cuda":
        # VAE slicing only. NOT enable_attention_slicing(): it replaces every
        # attention processor with SlicedAttnProcessor, which reads
        # encoder_hidden_states.shape directly -- but IP-Adapter passes a
        # (text_embeds, image_embeds) tuple there, so slicing crashes with
        # "'tuple' object has no attribute 'shape'". Torch SDPA is already
        # memory-efficient, so slicing buys nothing here anyway.
        pipe.enable_vae_slicing()
    return pipe


def probe_embed_shape(pipe):
    """Ask the installed diffusers what layout it expects, so we can match it."""
    dummy = Image.new("RGB", (224, 224))
    with torch.no_grad():
        embeds = pipe.prepare_ip_adapter_image_embeds(
            ip_adapter_image=[dummy], ip_adapter_image_embeds=None,
            device=DEV, num_images_per_prompt=1,
            do_classifier_free_guidance=True)
    return [tuple(e.shape) for e in embeds], embeds[0].dtype


def build_embeds(z, shape, dtype):
    """Pack a batch of EEG latents into the layout diffusers just reported.

    Layout is (2 * B * n_images, tokens, dim) with the unconditional half first.
    """
    B, dim = z.shape
    tokens = shape[1] if len(shape) == 3 else 1
    if tokens != 1:
        raise RuntimeError(
            f"expected a single-token IP-Adapter (got {tokens} tokens); "
            "use ip-adapter_sd15.bin, not the *_plus variant")
    pos = z.reshape(B, 1, dim)
    neg = torch.zeros_like(pos)
    return [torch.cat([neg, pos], dim=0).to(DEV, dtype)]


@torch.no_grad()
def generate_for_run(run_id, steps=50, guidance=7.5, ip_scale=1.0,
                     limit=None, seed=0, batch=4, use_mapped=True, use_prior=False,
                     use_nn=False):
    """Generate one image per test stimulus from that run's saved z_eeg."""
    zgen_p = RUN_DIR / f"{run_id}_zgen_test.npy"
    mapped_p = RUN_DIR / f"{run_id}_zeeg_test_mapped.npy"
    prior_p = RUN_DIR / f"{run_id}_zprior_test.npy"
    if use_nn:
        # nearest real training-image embedding to the bridged z (nn_condition.py)
        zz = torch.from_numpy(np.load(RUN_DIR / f"{run_id}_znn_test.npy")).float()
        order = np.load(RUN_DIR / f"{run_id}_znn_order.npy")
        print(f"using nearest-neighbour embeddings, norm {zz.norm(dim=-1).mean():.1f}")
    elif use_prior:
        # Diffusion-prior samples (prior.py): already real-CLIP-like embeddings
        # at the natural CLIP scale, so they go to IP-Adapter unchanged.
        zz = torch.from_numpy(np.load(prior_p)).float()
        order = np.load(RUN_DIR / f"{run_id}_zprior_order.npy")
        print(f"using diffusion-prior embeddings ({prior_p.name}), "
              f"norm {zz.norm(dim=-1).mean():.1f}")
    elif use_mapped and zgen_p.exists():
        # Dedicated generation head: trained with InfoNCE *and* a regression
        # onto the unnormalised CLIP embedding, so it both discriminates and
        # lands in the CLIP distribution. Its norm still undershoots (~10 vs
        # ~22), so rescale to the real CLIP scale before handing it over.
        g = torch.from_numpy(np.load(zgen_p)).float()
        gi = np.load(RUN_DIR / f"{run_id}_zgen_idx.npy")
        order = np.unique(gi)
        zz = torch.stack([g[gi == i].mean(0) for i in order])
        tgt = torch.from_numpy(np.load(DATA_DIR / "clip_train.npy")).float()
        zz = torch.nn.functional.normalize(zz, dim=-1) * tgt.norm(dim=-1).mean()
        print(f"using generation-head embeddings ({zgen_p.name}), "
              f"rescaled to norm {zz.norm(dim=-1).mean():.1f}")
    elif use_mapped and mapped_p.exists():
        # z_eeg trained with InfoNCE is only constrained up to relative angles,
        # so it sits orthogonal to the cone real CLIP embeddings occupy
        # (cos 0.01 with the dataset mean, vs 0.62 for real embeddings).
        # IP-Adapter is handed something unlike its training distribution and
        # paints generic images. clip_map.py projects it back in; see that file.
        zz = torch.from_numpy(np.load(mapped_p)).float()
        order = np.load(RUN_DIR / f"{run_id}_mapped_order.npy")
        print(f"using CLIP-mapped embeddings ({mapped_p.name})")
    else:
        z = torch.from_numpy(np.load(RUN_DIR / f"{run_id}_zeeg_test.npy")).float()
        idx = np.load(RUN_DIR / f"{run_id}_test_idx.npy")

        # average the per-subject latents for each stimulus: the model is joint,
        # so both subjects' EEG describe the same image and averaging cuts noise
        order = np.unique(idx)
        zz = torch.stack([
            torch.nn.functional.normalize(z[idx == i], dim=-1).mean(0)
            for i in order])
        zz = torch.nn.functional.normalize(zz, dim=-1)

        # restore the CLIP scale IP-Adapter expects
        bank = torch.from_numpy(np.load(DATA_DIR / "clip_train.npy")).float()
        zz = zz * bank.norm(dim=-1).mean()

    if limit:
        order, zz = order[:limit], zz[:limit]

    pipe = load_pipeline(ip_scale)
    shapes, dtype = probe_embed_shape(pipe)
    print(f"ip_adapter_image_embeds layout: {shapes}")

    # The CLIP image encoder was only needed to read off that layout. We feed
    # embeddings in directly, so diffusers never calls it again -- drop it and
    # hand ~1.2 GB back to a 6 GB card.
    if getattr(pipe, "image_encoder", None) is not None:
        pipe.image_encoder = None
        torch.cuda.empty_cache()

    out_dir = GEN_DIR / (f"{run_id}_nn" if use_nn else
                         f"{run_id}_prior" if use_prior else run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    for s in range(0, len(order), batch):
        chunk = zz[s:s + batch]
        embeds = build_embeds(chunk, shapes[0], dtype)
        gen = torch.Generator(DEV).manual_seed(seed + s)
        imgs = pipe(
            prompt=[""] * len(chunk), negative_prompt=[""] * len(chunk),
            ip_adapter_image_embeds=embeds, num_inference_steps=steps,
            guidance_scale=guidance, generator=gen, height=512, width=512,
        ).images
        for j, im in enumerate(imgs):
            im.save(out_dir / f"{int(order[s + j]):04d}.png")
        print(f"  {run_id}: {min(s + batch, len(order))}/{len(order)}", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(
        {"run_id": run_id, "stimulus_idx": order.tolist(), "steps": steps,
         "guidance": guidance, "ip_scale": ip_scale, "seed": seed}, indent=1))
    del pipe
    torch.cuda.empty_cache()
    return out_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--ip-scale", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw", action="store_true",
                   help="use unmapped z_eeg (produces generic images; see clip_map.py)")
    p.add_argument("--prior", action="store_true",
                   help="use diffusion-prior embeddings from prior.py; "
                        "writes to generated/<run-id>_prior/")
    p.add_argument("--nn", action="store_true",
                   help="use nearest real training embeddings from nn_condition.py; "
                        "writes to generated/<run-id>_nn/")
    a = p.parse_args()
    generate_for_run(a.run_id, a.steps, a.guidance, a.ip_scale, a.limit,
                     a.seed, a.batch, use_mapped=not a.raw, use_prior=a.prior,
                     use_nn=a.nn)
