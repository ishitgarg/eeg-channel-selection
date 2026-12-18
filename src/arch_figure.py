"""Architecture diagram for the paper: data -> search -> encoder -> distillation -> deployment.

    python arch_figure.py      # writes figures/paper/fig_architecture_overview.png

The small pictures are real, not drawn: EEG traces of participant 1 for the
example stimulus, the learned gate scores of the 10-participant search, the
example's real test image, its actual top-5 retrieval from the distilled
16-electrode student (seed 1) and the image generated from its embedding.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Ellipse
import numpy as np
from PIL import Image

from config import DATA_DIR, FIG_DIR, GEN_DIR, RESULT_DIR, RUN_DIR
from figures import _flat_pos
from graph import build_graph, load_channels
from metrics import ground_truth_paths

OUT = FIG_DIR / "paper" / "fig_architecture_overview.png"
EXAMPLE = "piglet"
STUDENT = "ten_k16_from_ten_search16_w6_seed0_kd_seed1"
BLUE, LBLUE, ORANGE, LORANGE = "#2a78d6", "#e7f1fb", "#eb6834", "#fbe9e1"
INK, MUTED, GRAY, LGRAY = "#262624", "#6b6a64", "#a3a29b", "#f0efec"
FS = 7


# ------------------------------------------------------------ primitives ----
def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="white", ec=INK, lw=1.0, ls=(0, (4, 2))))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="center", fontsize=FS + 1,
            weight="bold", color=INK)


def box(ax, x, y, w, h, text, fc=LBLUE, ec=BLUE, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            weight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p0, p1, text=None, color=MUTED, rad=0.0, fs=FS - 0.5, toff=(0, 0.9)):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=color,
                                 lw=1.0, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text,
                ha="center", va="bottom", fontsize=fs, color=color, style="italic")


def picture(ax, path, x, y, s, frame=None):
    im = np.asarray(Image.open(path).convert("RGB").resize((160, 160)))
    ax.imshow(im, extent=(x, x + s, y, y + s), zorder=3)
    if frame:
        ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=frame, lw=1.6, zorder=4))


def head(ax, cx, cy, r, colors, sizes, edge=None):
    """Top-down scalp map: 63 electrodes at their projected 10-05 positions."""
    xy = _flat_pos(load_channels())
    xy = xy / 1.62 * r * 0.93
    ax.add_patch(Circle((cx, cy), r, fill=False, ec=INK, lw=0.8))
    ax.plot([cx - 0.12 * r, cx, cx + 0.12 * r], [cy + 0.98 * r, cy + 1.13 * r, cy + 0.98 * r],
            color=INK, lw=0.8)
    ax.scatter(cx + xy[:, 0], cy + xy[:, 1], s=sizes, c=colors,
               edgecolors=edge if edge is not None else "none", linewidths=0.4, zorder=3)


def vector(ax, x, y, w, h, seed, cmap="Blues", n=9):
    vals = np.random.default_rng(seed).uniform(0.25, 1, n)
    cm = plt.get_cmap(cmap)
    for k, v in enumerate(vals):
        ax.add_patch(Rectangle((x, y + k * h / n), w, h / n, fc=cm(v), ec="white", lw=0.4))


def mini_graph(ax, cx, cy, s):
    pts = np.array([[0, 0], [1, .5], [1, -.5], [-1, .5], [-1, -.5], [0, 1.1], [0, -1.1]]) * s
    for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (3, 5), (2, 6), (4, 6), (1, 2), (3, 4)]:
        ax.plot(*zip(pts[a] + (cx, cy), pts[b] + (cx, cy)), color=BLUE, lw=0.8, alpha=0.7)
    ax.scatter(pts[:, 0] + cx, pts[:, 1] + cy, s=14, c="white", edgecolors=BLUE, lw=0.9, zorder=3)


# ------------------------------------------------------------------ data ----
def load_assets():
    ch = load_channels()
    gt = ground_truth_paths()
    names = [p.parent.name.split("_", 1)[1] for p in gt]
    ex = names.index(EXAMPLE)
    eeg = np.load(DATA_DIR / "eeg_test_sub-01.npy", mmap_mode="r")[ex].mean(0)[:, 20:]   # 63 x 80
    search = json.loads((RESULT_DIR / "ten_search16_w6_seed0.json").read_text())
    alpha, sel = np.array(search["alpha"]), set(search["selected_idx"])
    # actual top-5 of the distilled student for participant 1's trial of the example
    Y = np.load(DATA_DIR / "clip_test.npy")
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    z = np.load(RUN_DIR / f"{STUDENT}_zeeg_test.npy")
    idx, subj = np.load(RUN_DIR / f"{STUDENT}_test_idx.npy"), np.load(RUN_DIR / f"{STUDENT}_test_subj.npy")
    row = np.where((idx == ex) & (subj == 0))[0][0]
    top5 = np.argsort(-(z[row] / np.linalg.norm(z[row])) @ Y.T)[:5]
    gen = GEN_DIR / f"{STUDENT}_prior" / f"{ex:04d}.png"
    return ch, gt, ex, eeg, alpha, sel, top5, gen


# ------------------------------------------------------------------ draw ----
def main():
    ch, gt, ex, eeg, alpha, sel, top5, gen = load_assets()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.set_aspect("equal")
    ax.axis("off")
    gate = 1 / (1 + np.exp(-alpha))
    blues = plt.get_cmap("Blues")
    sel_col = [BLUE if i in sel else "#d9d8d2" for i in range(len(ch))]

    # ---- input ------------------------------------------------------------
    cx, cy = 8.5, 50.2
    ax.add_patch(Rectangle((cx - 6, cy - 3.6), 12, 5.6, fc=LGRAY, ec=INK, lw=0.8))
    ax.add_patch(Ellipse((cx, cy + 2.0), 12, 2.2, fc="#e3e2dc", ec=INK, lw=0.8))
    ax.add_patch(Ellipse((cx, cy - 3.6), 12, 2.2, fc=LGRAY, ec=INK, lw=0.8, zorder=0))
    ax.text(cx, cy - 0.9, "THINGS-EEG2", ha="center", va="center", fontsize=FS + 0.5, weight="bold")
    ax.text(cx, 40.6, "10 participants\n63 electrodes, 100 Hz\n1,654 training concepts\n200 unseen test concepts",
            ha="center", va="center", fontsize=FS - 1, color=MUTED, linespacing=1.3)
    # real EEG of participant 1 for the example image (8 electrodes, onset to 0.79 s)
    show = ["F1", "C3", "Cz", "P7", "PO7", "O1", "Oz", "O2"]
    x0, y0, w, h = 1.5, 30.0, 14, 6.2
    t = np.linspace(x0, x0 + w, eeg.shape[1])
    for k, name in enumerate(show):
        sig = eeg[ch.index(name)]
        sig = (sig - sig.mean()) / (np.abs(sig).max() + 1e-6)
        base = y0 + h - (k + 0.5) * h / len(show)
        # blue = one of the 16 selected electrodes, grey = discarded
        ax.plot(t, base + sig * 0.42 * h / len(show), color=BLUE if ch.index(name) in sel else GRAY,
                lw=0.6)
    ax.text(x0 + w / 2, y0 - 1.0, "EEG epoch, 63 × 80", ha="center", va="top", fontsize=FS - 0.5,
            color=MUTED)

    # ---- stage 1: search --------------------------------------------------
    panel(ax, 18, 29, 30, 26, "Learned electrode search")
    head(ax, 25.5, 40.5, 6.0, [blues(0.15 + 0.85 * (g - gate.min()) / np.ptp(gate)) for g in gate],
         [16 if i in sel else 8 for i in range(len(ch))],
         edge=[INK if i in sel else "none" for i in range(len(ch))])
    ax.text(25.5, 32.0, "learned gate per electrode\n(outlined = kept)", ha="center", va="center",
            fontsize=FS - 1, color=MUTED, linespacing=1.2)
    box(ax, 33.2, 45.0, 14, 5.0, "binary-Concrete gate\n$g_c=\\sigma((\\alpha_c+\\epsilon_c)/\\tau)$", fs=FS - 0.5)
    box(ax, 33.2, 38.6, 14, 5.4, "gates $\\alpha$ on validation:\n$L_{task}+\\lambda_1\\|g\\|_1+\\lambda_2 g^{T}Lg$",
        fs=FS - 0.5)
    box(ax, 33.2, 33.6, 14, 4.0, "weights $W$ on training:\n$L_{task}$", fs=FS - 0.5)
    mini_graph(ax, 46.0, 31.3, 0.9)
    ax.text(40.2, 30.6, "scalp graph $L$", ha="center", va="center", fontsize=FS - 1, color=MUTED)

    # ---- encoder: drawn layer by layer, each block is a tensor sized by its shape ----
    panel(ax, 51, 29, 48, 26, "Encoder $f$ (shared by search, teacher and student)")

    def cub(x, y, w, h, d, rows=None):
        dx, dy = 0.55 * d, 0.45 * d
        ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                             closed=True, fc="#9cc3ee", ec=BLUE, lw=0.8))
        ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                             closed=True, fc="#b9d4f3", ec=BLUE, lw=0.8))
        ax.add_patch(Rectangle((x, y), w, h, fc=LBLUE, ec=BLUE, lw=0.8))
        if rows:
            for i, on in enumerate(rows):
                if not on:
                    ax.add_patch(Rectangle((x, y + h - (i + 1) * h / len(rows)), w, h / len(rows),
                                           fc="#d9d8d2", ec="none"))
            ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=BLUE, lw=0.8))
        return x + w + dx

    def op(x0, x1, yy, name, detail):
        arrow(ax, (x0, yy), (x1, yy))
        ax.text((x0 + x1) / 2, yy + 0.6, name, ha="center", va="bottom", fontsize=FS - 1.6, weight="bold",
                color=INK, linespacing=1.1)
        ax.text((x0 + x1) / 2, yy - 0.6, detail, ha="center", va="top", fontsize=FS - 2.0, color=MUTED,
                linespacing=1.1)

    yc = 42.0      # vertical centre line of the blocks
    e = cub(52.0, yc - 4.5, 2.8, 9.0, 0.6, rows=[i % 3 != 1 for i in range(9)])
    ax.text(53.6, yc - 5.4, "63×80", ha="center", va="top", fontsize=FS - 1.5, color=INK)
    op(e + 0.4, 59.8, yc, "conv", "1×25, 40\n+ pool")
    e = cub(60.2, yc - 4.5, 2.2, 9.0, 2.6)
    ax.text(62.0, yc - 5.4, "63×40×40", ha="center", va="top", fontsize=FS - 1.5, color=INK)
    op(e + 0.5, 69.6, yc, "graph\nconv ×2", "Â·H·W\n→ 64")
    e = cub(70.0, yc - 4.5, 2.2, 9.0, 3.0)
    ax.text(71.9, yc - 5.4, "63×64×40", ha="center", va="top", fontsize=FS - 1.5, color=INK)
    op(e + 0.5, 79.4, yc, "attention", "channel,\nspatial,\ntemporal")
    e = cub(79.8, yc - 4.5, 2.2, 9.0, 3.0)
    ax.text(81.7, yc - 5.4, "63×64×40", ha="center", va="top", fontsize=FS - 1.5, color=INK)
    op(e + 0.5, 89.0, yc, "linear +\ntransf. ×4", "8 heads")
    e = cub(89.4, yc - 1.4, 3.6, 2.8, 0.5)
    ax.text(91.4, yc - 2.3, "40×256", ha="center", va="top", fontsize=FS - 1.5, color=INK)
    op(e + 0.4, 96.6, yc, "pool +\nMLP", "")
    for k in range(9):
        ax.add_patch(Rectangle((96.9, yc - 4.0 + k * 0.9), 1.2, 0.9,
                               fc="#eb6834" if k % 3 else "#fbe9e1", ec="white", lw=0.3))
    ax.text(97.5, yc - 4.6, "1024", ha="center", va="top", fontsize=FS - 1.5, color=INK)
    ax.text(51.8, 31.0, "grey rows: electrodes switched off by the gate; the mask is applied again after every layer",
            ha="left", va="center", fontsize=FS - 1.8, color=MUTED, style="italic")
    arrow(ax, (16.2, 42), (18.0, 42))
    arrow(ax, (48.0, 42), (51.0, 42), color=BLUE)

    # ---- teacher and student: distillation -----------------------------------------
    panel(ax, 1, 1, 62, 25.5, "Teacher → student distillation")
    head(ax, 7.0, 18.0, 4.2, [INK] * len(ch), [6] * len(ch))
    box(ax, 13.0, 15.0, 12.5, 6.0, "teacher $f_T$\n63 electrodes\ntrained first,\nthen frozen", fc=LGRAY, ec=GRAY, fs=FS - 1)
    head(ax, 7.0, 7.2, 4.2, sel_col, [10 if i in sel else 5 for i in range(len(ch))])
    box(ax, 13.0, 4.2, 12.5, 6.0, "student $f_S$\n16 electrodes\ntrained", fs=FS - 0.5, bold=False)
    vector(ax, 27.0, 15.0, 1.6, 6.0, seed=5, cmap="Greys")
    ax.text(27.8, 22.0, "$z_T$", ha="center", fontsize=FS)
    vector(ax, 27.0, 4.2, 1.6, 6.0, seed=6)
    ax.text(27.8, 2.9, "$z_S$", ha="center", fontsize=FS)
    arrow(ax, (25.5, 18.0), (27.0, 18.0))
    arrow(ax, (25.5, 7.2), (27.0, 7.2))
    box(ax, 31.0, 13.6, 14.5, 4.8, "distillation\n$L_{KD}=1-\\cos(z_S, z_T)$", fc=LORANGE, ec=ORANGE, fs=FS - 0.5)
    box(ax, 31.0, 4.6, 14.5, 4.8, "task loss\n$L_{task}$ = InfoNCE + MSE", fs=FS - 0.5)
    arrow(ax, (28.6, 18.0), (31.0, 16.6), color=ORANGE)
    arrow(ax, (28.6, 7.6), (31.0, 14.2), color=ORANGE)
    arrow(ax, (28.6, 6.6), (31.0, 6.8))
    picture(ax, gt[ex], 53.5, 14.8, 7.2)
    ax.text(57.1, 23.3, "viewed image", ha="center", fontsize=FS - 1, color=MUTED)
    box(ax, 48.0, 7.6, 13.0, 5.0, "frozen CLIP\nViT-H/14 → $y$", fc=LGRAY, ec=GRAY, fs=FS - 0.5)
    arrow(ax, (57.1, 14.8), (55.5, 12.6))
    arrow(ax, (48.0, 9.4), (45.5, 7.6))
    ax.text(38.25, 21.0, "$L_{student}=L_{task}+\\lambda_{kd}L_{KD}$", ha="center", fontsize=FS, color=INK)
    # the encoder above is what the teacher and the student are built from
    arrow(ax, (58.0, 29.0), (58.0, 26.5))
    ax.text(58.8, 27.75, "encoder used by teacher and student", ha="left", va="center",
            fontsize=FS - 1, color=MUTED, style="italic")

    # ---- deployment -------------------------------------------------------
    panel(ax, 65, 1, 34, 25.5, "Deployment · 16-electrode cap")
    head(ax, 70.2, 15.0, 4.0, sel_col, [10 if i in sel else 5 for i in range(len(ch))])
    # test trials are unseen images from the same ten participants (subject-dependent setting)
    ax.text(70.2, 8.9, "EEG of an unseen\ntest image,\n16 electrodes", ha="center", va="center",
            fontsize=FS - 1.2, color=MUTED, linespacing=1.15)
    vector(ax, 75.5, 12.0, 1.5, 6.0, seed=6)
    ax.text(76.25, 19.0, "$z$", ha="center", fontsize=FS)
    arrow(ax, (74.3, 15.0), (75.5, 15.0))
    ax.text(74.9, 15.6, "$f_S$", ha="center", va="bottom", fontsize=FS - 1.5, color=MUTED)
    arrow(ax, (63.0, 7.2), (66.0, 13.0))
    ax.text(88.0, 21.6, "zero-shot retrieval: top-5 of 200", ha="center", fontsize=FS - 0.5)
    for k, i in enumerate(top5):
        picture(ax, gt[i], 78.2 + k * 4.15, 16.0, 3.8, frame=BLUE if i == ex else None)
        ax.text(80.1 + k * 4.15, 15.3, str(k + 1), ha="center", va="top", fontsize=FS - 1.5, color=MUTED)
    arrow(ax, (77.0, 16.5), (78.1, 17.6))
    # generation uses z averaged over the 10 participants for the image, not one person's z
    box(ax, 78.2, 3.2, 10.5, 7.6, "$z$ averaged over\n10 participants\n→ ridge bridge →\nSD-1.5 + IP-Adapter",
        fc=LGRAY, ec=GRAY, fs=FS - 1.4)
    arrow(ax, (77.0, 13.0), (78.2, 8.5))
    picture(ax, gen, 90.0, 3.2, 7.6)
    arrow(ax, (88.7, 7.0), (90.0, 7.0))
    ax.text(93.8, 12.0, "generated", ha="center", fontsize=FS - 1, color=MUTED)

    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.03)
    print("wrote", OUT, "| top-5:", [gt[i].parent.name for i in top5])


if __name__ == "__main__":
    main()
