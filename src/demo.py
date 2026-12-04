"""Load a trained checkpoint and reproduce its headline result live.

Written for the mid semester demonstration. It trains nothing: it restores a
saved model, prints which electrodes the search kept, then runs the same two
hundred way zero shot retrieval used throughout the report and prints the
per subject table.

    python demo.py                  # 16 learned electrodes, ten subjects
    python demo.py --run ten_all63_seed0    # the full montage, for comparison
"""
from __future__ import annotations

import argparse
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)   # torch nested-tensor notice

import numpy as np
import torch

from config import Config, RUN_DIR
from graph import build_graph, load_channels, normalised_adjacency
from model import EEG2CLIP
import train

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RULE = "-" * 62


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="ten_k16_from_ten_search16_w6_seed0_kd_seed1")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    # Evaluation uses test time augmentation, which draws a random subset of
    # stimulus repetitions each pass, so the figure moves by a few tenths from
    # run to run. Seeding keeps a demonstration reproducible.
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)   # the repetition subsets are drawn with numpy

    ckpt_path = RUN_DIR / f"{a.run}.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"no checkpoint at {ckpt_path}")

    print(RULE)
    print(f"  loading {ckpt_path.name}")
    ckpt = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    cfg = Config(**ckpt["cfg"])
    selected = ckpt["selected"]

    channels = load_channels()
    A, _, _ = build_graph(channels, cfg.graph_sigma, cfg.graph_threshold)
    a_hat = normalised_adjacency(A)

    model = EEG2CLIP(cfg, a_hat, n_subjects=len(cfg.subjects)).to(DEV)
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.gate.set_fixed(selected)

    names = [channels[i] for i in selected]
    print(f"  device      : {DEV}")
    print(f"  subjects    : {len(cfg.subjects)}")
    print(f"  electrodes  : {len(selected)} of {len(channels)}")
    print(f"  kept        : {', '.join(names)}")
    print(RULE)
    print("  evaluating on 200 held-out concepts, none seen in training ...")

    t0 = time.time()
    with torch.no_grad():
        res, *_ = train.evaluate(model, cfg, "test")
    secs = time.time() - t0

    print(RULE)
    print(f"  {'subject':<10}{'top-1':>9}{'top-5':>9}")
    for sub in cfg.subjects:
        m = res[sub]
        print(f"  {sub:<10}{m['top1']*100:>8.2f}%{m['top5']*100:>8.2f}%")
    o = res["overall"]
    print(RULE)
    print(f"  {'OVERALL':<10}{o['top1']*100:>8.2f}%{o['top5']*100:>8.2f}%")
    print(f"  {'chance':<10}{0.5:>8.2f}%{2.5:>8.2f}%")
    print(f"\n  {o['top1']*100/0.5:.0f} times chance, computed in {secs:.0f} s")
    print(RULE)


if __name__ == "__main__":
    main()
