"""Live image-generation demo: real test picture next to the image generated from EEG.

Uses the saved test-set embeddings of the final 16-electrode student (the same ones behind the
report's Fig. 5.12) and the same frozen Stable Diffusion 1.5 + IP-Adapter settings (25 steps,
guidance 7.5). Writes only to generated/live_demo/, so the report's images are never touched.

    python live_generate.py                 # 4 random test pictures
    python live_generate.py --n 6 --seed 3  # 6 other random pictures
    python live_generate.py --ids 1 15 42   # specific test pictures (0-199)
    python live_generate.py --all63         # use the 63-electrode teacher instead
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import GEN_DIR, RUN_DIR
from generate import DEV, build_embeds, load_pipeline, probe_embed_shape
from metrics import ground_truth_paths

STUDENT = "ten_k16_from_ten_search16_w6_seed0_kd_seed1"
TEACHER = "ten_all63_seed0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4, help="number of random test pictures")
    p.add_argument("--seed", type=int, default=0, help="which random pictures")
    p.add_argument("--ids", type=int, nargs="*", help="specific test pictures, 0-199")
    p.add_argument("--all63", action="store_true", help="use the 63-electrode model")
    a = p.parse_args()

    run = TEACHER if a.all63 else STUDENT
    z = torch.from_numpy(np.load(RUN_DIR / f"{run}_zprior_test.npy")).float()
    order = np.load(RUN_DIR / f"{run}_zprior_order.npy")
    ids = a.ids if a.ids else sorted(np.random.default_rng(a.seed).choice(len(order), a.n, replace=False).tolist())
    rows = [int(np.where(order == i)[0][0]) for i in ids]
    gt = ground_truth_paths()
    print(f"model: {'all 63 electrodes' if a.all63 else '16 learned electrodes'}")
    print("test pictures:", ", ".join(gt[i].parent.name.split('_', 1)[1] for i in ids))

    t0 = time.time()
    pipe = load_pipeline(1.0)
    shapes, dtype = probe_embed_shape(pipe)
    if getattr(pipe, "image_encoder", None) is not None:
        pipe.image_encoder = None
        torch.cuda.empty_cache()
    print(f"generator loaded in {time.time() - t0:.0f} s; drawing {len(ids)} images ...")

    out = GEN_DIR / "live_demo"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for k, (i, r) in enumerate(zip(ids, rows)):
        t1 = time.time()
        img = pipe(prompt=[""], negative_prompt=[""],
                   ip_adapter_image_embeds=build_embeds(z[r:r + 1], shapes[0], dtype),
                   num_inference_steps=25, guidance_scale=7.5,
                   generator=torch.Generator(DEV).manual_seed(i),
                   height=512, width=512).images[0]
        img.save(out / f"{i:04d}_generated.png")
        tiles.append((Image.open(gt[i]).convert("RGB").resize((256, 256)), img.resize((256, 256)),
                      gt[i].parent.name.split("_", 1)[1].replace("_", " ")))
        print(f"  {k + 1}/{len(ids)}  {tiles[-1][2]:<20} {time.time() - t1:.1f} s", flush=True)

    # side-by-side sheet: real picture on top, generated below
    W, H = max(256 * len(tiles) + 10 * (len(tiles) + 1), 760), 256 * 2 + 90
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for k, (real, gen, name) in enumerate(tiles):
        x = 10 + k * 266
        d.text((x, 6), name, fill="black", font=font)
        sheet.paste(real, (x, 32))
        sheet.paste(gen, (x, 32 + 256 + 10))
    d.text((10, H - 26), "top: picture the person saw   |   bottom: generated from "
           + ("all 63 electrodes" if a.all63 else "16 learned electrodes"), fill="black", font=font)
    sheet_path = out / ("sheet_63.png" if a.all63 else "sheet_16.png")
    sheet.save(sheet_path)
    print(f"saved {sheet_path}  (total {time.time() - t0:.0f} s)")
    if os.name == "nt":
        os.startfile(sheet_path)


if __name__ == "__main__":
    main()
