"""Layer-by-layer diagram of the EEG encoder, drawn the way network architectures usually are:
each tensor is a block sized by its shape, each arrow carries the layer that produces the next one.

    python encoder_figure.py      # writes figures/paper/fig_encoder_layers.png

All sizes follow model.py with the final configuration: 63 electrodes, 80 samples, 40 temporal
filters (kernel 1x25) and average pooling by 2, two GCN layers of width 64, factorised attention
with 4 heads, a 4-layer transformer of width 256 (8 heads, feed-forward 1024) and a 1024-d output.
Three rows so that the labels stay legible at report width.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from config import FIG_DIR

OUT = FIG_DIR / "paper" / "fig_encoder_layers.png"
BLUE, LBLUE, MID, ORANGE, LORANGE = "#2a78d6", "#dbe9f8", "#9cc3ee", "#eb6834", "#fbe3d6"
INK, MUTED, GREY = "#262624", "#5f5e58", "#d9d8d2"
F_OP, F_SUB, F_SHAPE, F_NOTE = 11.5, 9.6, 10.5, 9.0


def cuboid(ax, x, y, w, h, d, rows=None):
    """Front face (w x h) at (x, y) with depth d drawn up and to the right; returns right edge."""
    dx, dy = 0.55 * d, 0.45 * d
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc=MID, ec=BLUE, lw=1.1))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc="#b9d4f3", ec=BLUE, lw=1.1))
    ax.add_patch(Rectangle((x, y), w, h, fc=LBLUE, ec=BLUE, lw=1.1))
    if rows:   # grey bands = electrodes switched off by the gate
        for i, on in enumerate(rows):
            if not on:
                ax.add_patch(Rectangle((x, y + h - (i + 1) * h / len(rows)), w, h / len(rows), fc=GREY, ec="none"))
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=BLUE, lw=1.1))
    return x + w + dx


def arrow(ax, x0, x1, y, label, sub):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=15, lw=1.5,
                                 color=INK, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2, y + 0.7, label, ha="center", va="bottom", fontsize=F_OP, weight="bold", color=INK)
    ax.text((x0 + x1) / 2, y - 0.7, sub, ha="center", va="top", fontsize=F_SUB, color=MUTED, linespacing=1.25)


def shape(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="top", fontsize=F_SHAPE, color=INK, family="DejaVu Sans Mono")


def wrap(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.2,
                                 color=MUTED, ls="--", connectionstyle="arc3,rad=0.0"))


def main():
    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    ax.set_xlim(0, 86)
    ax.set_ylim(-2.5, 60)
    ax.set_aspect("equal")
    ax.axis("off")
    gate = [i % 3 != 1 for i in range(9)]   # illustrative: grey rows = electrodes switched off

    # ---- row 1: input -> gate -> temporal conv --------------------------------------
    y = 44.0
    e = cuboid(ax, 2, y, 5.0, 9.0, 1.0)
    shape(ax, 4.8, y - 0.8, "input x\n63 × 80")
    ax.text(4.8, y + 10.5, "electrodes × time", ha="center", fontsize=F_NOTE, color=MUTED)
    arrow(ax, e + 1.0, 26.0, y + 4.5, "Electrode gate", "x ⊙ m,  m ∈ {0,1}⁶³\nbinary Concrete gates")
    e = cuboid(ax, 27, y, 5.0, 9.0, 1.0, rows=gate)
    shape(ax, 29.8, y - 0.8, "masked x\n63 × 80")
    arrow(ax, e + 1.0, 52.0, y + 4.5, "Temporal conv", "Conv 1×25, 40 filters\nAvgPool 1×2, GELU")
    e = cuboid(ax, 53, y - 0.5, 4.0, 10.0, 4.5)
    shape(ax, 56.2, y - 1.3, "63 × 40 × 40")
    ax.text(56.2, y + 12.6, "electrodes × filters × time", ha="center", fontsize=F_NOTE, color=MUTED)
    wrap(ax, 56.0, y - 5.4, 3.0, 36.6)

    # ---- row 2: two graph convolutions -> factorised attention ----------------------
    y = 23.5
    arrow(ax, 1.5, 18.0, y + 5.0, "Graph conv 1", "Â·H·W,  40 → 64\nLayerNorm, GELU")
    e = cuboid(ax, 19, y, 4.0, 10.0, 5.5)
    shape(ax, 22.4, y - 0.8, "63 × 64 × 40")
    arrow(ax, e + 1.0, 43.0, y + 5.0, "Graph conv 2", "Â·H·W,  64 → 64\nLayerNorm, GELU")
    e = cuboid(ax, 44, y, 4.0, 10.0, 5.5)
    shape(ax, 47.4, y - 0.8, "63 × 64 × 40")
    arrow(ax, e + 1.5, 70.0, y + 5.0, "Attention", "channel (squeeze-excite)\nspatial MHA, 4 heads\ntemporal MHA, 4 heads")
    e = cuboid(ax, 71, y, 4.0, 10.0, 5.5)
    shape(ax, 74.4, y - 0.8, "63 × 64 × 40")
    ax.text(74.0, 52.0, "Â: normalised adjacency\nof the scalp graph", ha="center", va="center",
            fontsize=F_NOTE, color=MUTED, linespacing=1.2)
    wrap(ax, 74.0, y - 5.6, 3.0, 13.6)

    # ---- row 3: flatten + linear -> transformer -> pool + MLP -> z -------------------
    y = 3.0
    arrow(ax, 1.5, 18.0, y + 3.0, "Linear", "63·64 = 4032 → 256\n+ positional and\nparticipant embeddings")
    e = cuboid(ax, 19, y + 0.8, 8.0, 4.4, 1.0)
    shape(ax, 23.5, y - 0.1, "40 × 256")
    ax.text(23.5, y + 6.8, "time × features", ha="center", fontsize=F_NOTE, color=MUTED)
    arrow(ax, e + 1.0, 45.0, y + 3.0, "Transformer × 4", "8 heads, feed-forward\n1024, pre-norm")
    e = cuboid(ax, 46, y + 0.8, 8.0, 4.4, 1.0)
    shape(ax, 50.5, y - 0.1, "40 × 256")
    arrow(ax, e + 1.0, 71.0, y + 3.0, "Pool + MLP", "mean over time\nMLP 256 → 512 → 1024")
    for k in range(10):
        ax.add_patch(Rectangle((72.0, y - 1.5 + k * 0.9), 1.8, 0.9, fc=ORANGE if k % 3 else LORANGE,
                               ec="white", lw=0.5))
    shape(ax, 72.9, y - 2.0, "z  1024")
    ax.text(80.5, y + 3.0, "CLIP\nimage\nspace", ha="center", va="center", fontsize=F_OP, color=ORANGE,
            weight="bold", linespacing=1.15)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=250, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
