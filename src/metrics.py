"""Image-space evaluation: FID, SSIM, LPIPS, CLIP similarity.

Generated images live in generated/<run_id>/<stimulus_idx>.png; ground truth is
the original stimulus from official/test_images.

SSIM / LPIPS / CLIP are paired (generation i against stimulus i). FID compares
the two 200-image distributions -- worth noting in the write-up that FID over
200 samples is heavily biased upward, so it is only meaningful *relative*
between the ablation rows, never as an absolute number.

The CLIP metric deliberately uses ViT-B/32, not the ViT-H/14 the model was
trained to hit, so it is not scoring the model in its own training space.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import EVAL_CLIP_MODEL, GEN_DIR, METADATA, RESULT_DIR, TEST_IMG_DIR

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RES = 256          # everything is compared at this resolution


def ground_truth_paths():
    m = np.load(METADATA, allow_pickle=True).item()
    return [TEST_IMG_DIR / c / f
            for c, f in zip(m["test_img_concepts"], m["test_img_files"])]


def load_stack(paths, res=RES):
    """-> uint8 tensor (N, 3, res, res)"""
    out = torch.empty(len(paths), 3, res, res, dtype=torch.uint8)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((res, res), Image.BICUBIC)
        out[i] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
    return out


@torch.no_grad()
def clip_similarity(gen_u8, real_u8, batch=32):
    # CLIPVisionModelWithProjection rather than CLIPModel.get_image_features:
    # in transformers 5.x the latter returns a BaseModelOutputWithPooling
    # object, not a tensor, so it cannot be normalised directly. The projection
    # model exposes the projected embedding unambiguously as .image_embeds.
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(
        EVAL_CLIP_MODEL).to(DEV).eval()
    proc = CLIPImageProcessor.from_pretrained(EVAL_CLIP_MODEL)

    def embed(stack):
        zs = []
        for s in range(0, len(stack), batch):
            imgs = [Image.fromarray(x.permute(1, 2, 0).numpy())
                    for x in stack[s:s + batch]]
            px = proc(images=imgs, return_tensors="pt").pixel_values.to(DEV)
            zs.append(F.normalize(model(px).image_embeds, dim=-1).cpu())
        return torch.cat(zs)

    zg, zr = embed(gen_u8), embed(real_u8)
    del model
    torch.cuda.empty_cache()

    paired = (zg * zr).sum(-1)                       # cosine, generation vs GT
    sim = zg @ zr.t()                                # 200-way retrieval on pixels
    rank = (sim.argsort(dim=-1, descending=True)
            == torch.arange(len(zg))[:, None]).float().argmax(-1) + 1
    return {
        "clip_score": paired.mean().item(),
        "clip_top1": (rank == 1).float().mean().item(),
        "clip_top5": (rank <= 5).float().mean().item(),
    }


@torch.no_grad()
def pixel_metrics(gen_u8, real_u8):
    from torchmetrics.functional.image import structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    g = gen_u8.float() / 255.0
    r = real_u8.float() / 255.0
    ssim = structural_similarity_index_measure(g, r, data_range=1.0).item()

    lp = LearnedPerceptualImagePatchSimilarity(net_type="alex",
                                              normalize=True).to(DEV)
    vals = []
    for s in range(0, len(g), 16):
        vals.append(lp(g[s:s + 16].to(DEV), r[s:s + 16].to(DEV)).item()
                    * len(g[s:s + 16]))
    del lp
    torch.cuda.empty_cache()
    return {"ssim": ssim, "lpips": sum(vals) / len(g)}


@torch.no_grad()
def fid(gen_u8, real_u8, batch=32):
    from torchmetrics.image.fid import FrechetInceptionDistance

    m = FrechetInceptionDistance(feature=2048, normalize=False).to(DEV)
    for s in range(0, len(real_u8), batch):
        m.update(real_u8[s:s + batch].to(DEV), real=True)
    for s in range(0, len(gen_u8), batch):
        m.update(gen_u8[s:s + batch].to(DEV), real=False)
    v = m.compute().item()
    del m
    torch.cuda.empty_cache()
    return {"fid": v}


def evaluate_run(run_id: str):
    gen_dir = GEN_DIR / run_id
    manifest = json.loads((gen_dir / "manifest.json").read_text())
    order = manifest["stimulus_idx"]

    gt_all = ground_truth_paths()
    gen_paths = [gen_dir / f"{i:04d}.png" for i in order]
    real_paths = [gt_all[i] for i in order]
    missing = [p for p in gen_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} generations missing, e.g. {missing[0]}")

    gen = load_stack(gen_paths)
    real = load_stack(real_paths)
    print(f"{run_id}: scoring {len(gen)} pairs at {RES}px")

    out = {"n_images": len(gen)}
    out.update(fid(gen, real))
    out.update(pixel_metrics(gen, real))
    out.update(clip_similarity(gen, real))

    path = RESULT_DIR / f"{run_id}_image_metrics.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    a = p.parse_args()
    evaluate_run(a.run_id)
