"""Figures for the 10-subject results, as handed to the paper writers.

    python paper_figures.py      # writes into figures/paper/

Every number is read from results/*.json, none typed in by hand. Main 16-electrode
result = the 10-subject searched set + distillation, mean over seeds 0-2.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from config import FIG_DIR, RESULT_DIR
from figures import _flat_pos, _head
from graph import load_channels

OUT = FIG_DIR / "paper"
BLUE, ORANGE, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#a3a29b", "#262624", "#6b6a64"
SEEDS = (0, 1, 2)
MAIN = "ten_k16_from_ten_search16_w6_seed0_kd"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11})


def res(name):
    return json.loads((RESULT_DIR / f"{name}.json").read_text())


def acc(name, key="overall"):
    t = res(name)["test"][key]
    return 100 * t["top1"], 100 * t["top5"]


def seeds(base):
    a = np.array([acc(f"{base}_seed{s}") for s in SEEDS])
    return a.mean(0), a.std(0, ddof=1), a


def _grid(ax):
    ax.yaxis.grid(True, color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)


def fig_budget():
    """Top-1/top-5 vs electrode count, all trained with distillation."""
    full = acc("ten_all63_seed0")
    m16, s16, _ = seeds(MAIN)
    kd = [m16, acc("ten_k20_kd_seed0"), acc("ten_k24_kd_seed0")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(3)
    for j, (ax, lab) in enumerate(zip(axes, ("Top-1 accuracy (%)", "Top-5 accuracy (%)"))):
        bars = ax.bar(x, [v[j] for v in kd], 0.55, color=BLUE)
        # only 16 electrodes has seeds; 20 and 24 are single runs
        ax.errorbar(x[0], m16[j], yerr=s16[j], color=INK, capsize=4, lw=1)
        for b in bars:   # values inside the bar, clear of the 63 line
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.5, f"{b.get_height():.1f}",
                    ha="center", va="center", fontsize=8.5, color="white", weight="bold")
        ax.axhline(full[j], color=INK, ls="--", lw=1.2)
        ax.text(-0.45, full[j] * 1.025, f"all 63 electrodes: {full[j]:.1f}", fontsize=8, color=INK)
        ax.set_xticks(x, ["16", "20", "24"])
        ax.set_xlabel("electrodes kept")
        ax.set_ylabel(lab)
        ax.set_ylim(0, full[j] * 1.25)
        _grid(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_baselines():
    """Random vs learned (with distillation) vs all 63."""
    rnd = np.array([acc(f"ten_random16_d{d}_seed0") for d in range(3)])
    kd_m, kd_s, kd_all = seeds(MAIN)
    rows = [("16 random electrodes", rnd.mean(0), rnd.std(0, ddof=1), rnd, GRAY),
            ("16 learned electrodes", kd_m, kd_s, kd_all, BLUE),
            ("all 63 electrodes", np.array(acc("ten_all63_seed0")), None, None, INK)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    y = np.arange(len(rows))[::-1]
    for j, (ax, lab) in enumerate(zip(axes, ("Top-1 accuracy (%)", "Top-5 accuracy (%)"))):
        for yi, (name, m, s, pts, c) in zip(y, rows):
            ax.barh(yi, m[j], 0.55, color=c, xerr=None if s is None else s[j], capsize=4,
                    error_kw={"ecolor": INK, "lw": 1})
            if pts is not None:
                ax.scatter(pts[:, j], np.full(len(pts), yi), s=18, color="white",
                           edgecolors=INK, lw=0.8, zorder=3)
            right = max([m[j]] + ([] if s is None else [m[j] + s[j]])
                        + ([] if pts is None else list(pts[:, j])))
            ax.annotate(f"{m[j]:.1f}", (right, yi), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.axvline({0: 0.5, 1: 2.5}[j], color=MUTED, ls=":", lw=1)
        ax.set_xlabel(lab)
        ax.set_xlim(0, 65 if j else 28)
        ax.xaxis.grid(True, color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [r[0] for r in rows])
    fig.text(0.99, -0.02, "dots: individual seeds / random draws; error bars: sd; dotted line: chance",
             ha="right", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig_baselines.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_per_subject():
    """Top-1 per participant: learned 16 + distillation (mean of 3 seeds) vs all 63.

    Each model's points are joined by a line across participants as a reading
    aid; participants are independent, so the slopes carry no meaning.
    """
    subs = [f"sub-{i:02d}" for i in range(1, 11)]
    kd = np.array([[acc(f"{MAIN}_seed{s}", sub)[0] for sub in subs] for s in SEEDS]).mean(0)
    full = np.array([acc("ten_all63_seed0", sub)[0] for sub in subs])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(10)
    ax.vlines(x, np.minimum(kd, full), np.maximum(kd, full), color="#d9d8d2", lw=2, zorder=1)
    ax.plot(x, full, color=INK, lw=1.2, zorder=2)
    ax.plot(x, kd, color=BLUE, lw=1.2, zorder=2)
    ax.scatter(x, full, s=46, color=INK, zorder=3, label="all 63 electrodes", edgecolors="white", lw=1.5)
    ax.scatter(x, kd, s=46, color=BLUE, zorder=3, label="16 learned + distillation (mean of 3 seeds)",
               edgecolors="white", lw=1.5)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1)
    ax.set_xticks(x, [s.replace("sub-", "S") for s in subs])
    ax.set_xlabel("participant")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_ylim(0, 35)
    _grid(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_per_subject.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_topomap():
    r = res("ten_search16_w6_seed0")
    ch = load_channels()
    xy = _flat_pos(ch)
    gate = 1 / (1 + np.exp(-np.array(r["alpha"])))
    sel = set(r["selected_idx"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    _head(axes[0])
    s = axes[0].scatter(*xy.T, c=gate, s=210, cmap="Blues", vmin=gate.min(), vmax=gate.max(),
                        zorder=2, edgecolors=MUTED, linewidths=0.5)
    # inset colour bar, so panel (a) keeps the same size as panel (b)
    fig.colorbar(s, cax=axes[0].inset_axes([1.0, 0.15, 0.03, 0.7]),
                 label=r"learned gate $\sigma(\alpha_c)$")
    axes[0].set_title("(a) Learned electrode importance")
    _head(axes[1])
    col = [BLUE if i in sel else "#e6e5e0" for i in range(len(ch))]
    axes[1].scatter(*xy.T, c=col, s=210, zorder=2, edgecolors=MUTED, linewidths=0.5)
    for i in sel:
        axes[1].annotate(ch[i], xy[i], fontsize=6, ha="center", va="center", zorder=3,
                         color="white", weight="bold")
    axes[1].set_title(f"(b) The {len(sel)} electrodes kept")
    for ax in axes:   # FT9/FT10/TP9/TP10 sit outside the head outline
        ax.set_xlim(-2.45, 2.45)
        ax.set_ylim(-2.0, 2.0)
    fig.savefig(OUT / "fig_selected_electrodes.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_search():
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, c, lab in (("ten_search16_w6_seed0", BLUE, "6-epoch warm-up"),
                         ("ten_search16_seed0", ORANGE, "2-epoch warm-up (failed)")):
        h = [p for p in res(name)["search_history"] if p.get("n_open") is not None]
        ep, n = [p["epoch"] + 1 for p in h], [p["n_open"] for p in h]
        ax.plot(ep, n, color=c, lw=2, marker="o", ms=5, mec="white")
        ax.annotate(lab, (ep[-1], n[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.axhline(16, color=MUTED, ls=":", lw=1)
    ax.text(17.9, 17.5, "target: 16 electrodes", ha="right", fontsize=8, color=MUTED)
    ax.set_xlabel("search epoch")
    ax.set_ylabel("open electrode gates")
    ax.set_xlim(0.5, 18)
    ax.set_ylim(-2, 68)
    _grid(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_search_dynamics.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_pipeline():
    """Search -> teacher -> student with distillation -> 16-electrode deployment."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fc", ec=BLUE, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK,
                weight="bold" if bold else "normal", linespacing=1.4)

    def arrow(x0, y0, x1, y1, text=None, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, ls=ls))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, text, ha="center", fontsize=7.5, color=MUTED)

    heads = [(0.1, "1. Electrode search"), (3.1, "2. Teacher"), (6.1, "3. Student + distillation"),
             (9.1, "4. Deployment")]
    for x, t in heads:
        ax.text(x + 1.35, 3.95, t, ha="center", fontsize=10, weight="bold", color=INK)
    box(0.1, 2.3, 2.7, 1.3, "63-electrode EEG\n× learnable gates (Concrete)\nbi-level: gates on val,\nweights on train")
    box(0.1, 0.5, 2.7, 1.2, "L1 sparsity + graph-Laplacian\npenalty on scalp graph\n→ keep top-16 gates")
    arrow(1.45, 2.3, 1.45, 1.7)
    box(3.1, 2.3, 2.7, 1.3, "Encoder trained on\nall 63 electrodes\n(InfoNCE + MSE to CLIP)")
    box(3.1, 0.5, 2.7, 1.2, "frozen after training;\nused only during\nstudent training", fc="#f4f3ef", ec=GRAY)
    arrow(4.45, 2.3, 4.45, 1.7)
    box(6.1, 2.3, 2.7, 1.3, "Fresh encoder on the\n16 electrodes kept in stage 1\n(InfoNCE + MSE to CLIP)")
    box(6.1, 0.5, 2.7, 1.2, "+ λ · (1 − cos(student, teacher))\nteacher sees all 63,\nstudent sees 16", fc="#fdf0ea", ec=ORANGE)
    arrow(5.8, 1.1, 6.1, 1.1)
    arrow(7.45, 1.7, 7.45, 2.3)
    box(9.1, 2.3, 2.7, 1.3, "16-electrode cap only\n→ EEG embedding in\nCLIP image space", bold=True)
    box(9.1, 0.5, 2.7, 1.2, "zero-shot retrieval\n(200 unseen images)\nimage generation (SD-1.5)", fc="#f4f3ef", ec=GRAY)
    arrow(8.8, 2.95, 9.1, 2.95)
    arrow(10.45, 2.3, 10.45, 1.7)
    fig.savefig(OUT / "fig_pipeline.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_budget, fig_baselines, fig_per_subject, fig_topomap, fig_search, fig_pipeline):
        f()
        print("done", f.__name__)
