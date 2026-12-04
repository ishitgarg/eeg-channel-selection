"""Real test image above images generated from EEG by each model, for a slide.

    python gallery.py                      # fixed concepts used in the earlier preview
    python gallery.py --random 12 --seed 0 # an unbiased random draw of stimuli

Rows: the real image, then one row per image set in generated/. The images are
not chosen by quality; pass --random to show a draw nobody picked.
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from config import GEN_DIR
from metrics import ground_truth_paths

SETS = [("16 electrodes", "ten_k16_from_ten_search16_w6_seed0_kd_seed1_prior"),
        ("63 electrodes", "ten_all63_seed0_prior")]
PREVIEW = ["aircraft_carrier", "banana", "bench", "cat", "cheetah", "croissant",
           "elephant", "grasshopper", "lampshade", "orange", "popsicle", "robot"]
CELL, LABEL_W = 160, 130


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--random", type=int, default=0, help="draw this many stimuli at random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    gt = ground_truth_paths()
    names = [g.parent.name.split("_", 1)[1] for g in gt]   # '00001_aircraft_carrier' -> name
    if a.random:
        idx = sorted(np.random.default_rng(a.seed).choice(len(gt), a.random, replace=False))
    else:
        idx = [names.index(n) for n in PREVIEW]

    rows = [("real image", lambda i: gt[i])] + [
        (label, lambda i, d=d: GEN_DIR / d / f"{i:04d}.png") for label, d in SETS]
    W, H = LABEL_W + CELL * len(idx), CELL * len(rows)
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, path) in enumerate(rows):
        draw.text((6, r * CELL + CELL // 2 - 6), label, fill="black")
        for c, i in enumerate(idx):
            im = Image.open(path(i)).convert("RGB").resize((CELL - 4, CELL - 4))
            sheet.paste(im, (LABEL_W + c * CELL + 2, r * CELL + 2))
            if r == 0:
                draw.text((LABEL_W + c * CELL + 6, 6), names[i], fill="yellow")
    out = a.out or GEN_DIR / (f"gallery_random{a.random}_seed{a.seed}.png" if a.random
                              else "gallery_preview.png")
    sheet.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
