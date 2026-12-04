"""Figures for the report.

    fig1_graph.png        the electrode graph the Laplacian is built from
    fig2_topomap.png      learned alpha and the selected set, on the scalp
    fig3_stability.png    how often each electrode is picked across seeds
    fig4_search.png       search curves (task loss, open gates, topology)
    fig5_ksweep.png       accuracy vs channel budget
    fig6_samples.png      generated vs original stimulus grid
"""
from __future__ import annotations

import json
import re

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import FIG_DIR, GEN_DIR, METADATA, RESULT_DIR, TEST_IMG_DIR
from graph import build_graph, electrode_positions, load_channels


def _load(base):
    out = []
    for p in sorted(RESULT_DIR.glob(f"{base}_seed*.json")):
        out.append(json.loads(p.read_text()))
    return out


def _flat_pos(ch):
    """Azimuthal-equidistant 2-D projection of the electrode positions."""
    pos = electrode_positions(ch)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    r = np.linalg.norm(pos, axis=1)
    theta = np.arccos(np.clip(z / r, -1, 1))
    phi = np.arctan2(y, x)
    return np.stack([theta * np.cos(phi), theta * np.sin(phi)], 1)


def _head(ax):
    ax.add_patch(plt.Circle((0, 0), 1.62, fill=False, lw=2, color="k"))
    ax.plot([0, -0.12, 0, 0.12, 0], [1.62, 1.50, 1.78, 1.50, 1.62], "k", lw=2)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.9, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_graph():
    ch = load_channels()
    A, L, _ = build_graph(ch)
    xy = _flat_pos(ch)
    fig, ax = plt.subplots(figsize=(6, 6))
    _head(ax)
    # edge weights span only 0.107..0.411, so map that range onto the full
    # width/alpha scale instead of using the raw weight as a multiplier
    w = A[A > 0]
    lo, hi = w.min(), w.max()
    for i in range(len(ch)):
        for j in range(i + 1, len(ch)):
            if A[i, j] > 0:
                f = (A[i, j] - lo) / (hi - lo + 1e-9)
                ax.plot(*zip(xy[i], xy[j]), color="tab:blue",
                        lw=0.6 + 3.0 * f, alpha=0.25 + 0.55 * f, zorder=1)
    ax.scatter(*xy.T, s=110, c="w", edgecolors="k", linewidths=0.8, zorder=2)
    for k, c in enumerate(ch):
        ax.annotate(c, xy[k], fontsize=5.5, ha="center", va="center", zorder=3)
    ax.set_title(f"Electrode graph: {int((A>0).sum()//2)} edges\n"
                 r"$A_{ij}=\exp(-d_{ij}^2/\sigma^2)$, cut at $d>1.5$")
    fig.savefig(FIG_DIR / "fig1_graph.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_topomap():
    runs = _load("full")
    if not runs:
        return
    ch = load_channels()
    xy = _flat_pos(ch)
    r = runs[0]
    alpha = np.array(r["alpha"]) if r.get("alpha") else np.zeros(len(ch))
    gate = 1 / (1 + np.exp(-alpha))
    sel = set(r["selected_idx"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    _head(axes[0])
    s = axes[0].scatter(*xy.T, c=gate, s=210, cmap="magma",
                        vmin=gate.min(), vmax=gate.max(), zorder=2,
                        edgecolors="k", linewidths=0.4)
    fig.colorbar(s, ax=axes[0], shrink=0.75, label=r"gate $\sigma(\alpha_i)$")
    axes[0].set_title(r"learned architecture parameters $\alpha$")

    _head(axes[1])
    col = ["tab:red" if i in sel else "0.85" for i in range(len(ch))]
    axes[1].scatter(*xy.T, c=col, s=210, zorder=2, edgecolors="k", linewidths=0.4)
    for i in sel:
        axes[1].annotate(ch[i], xy[i], fontsize=6, ha="center", va="center",
                         zorder=3, color="w", weight="bold")
    axes[1].set_title(f"selected k={len(sel)}   "
                      rf"$\alpha^T L \alpha$={r['topology_score']:.2f}")
    fig.savefig(FIG_DIR / "fig2_topomap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_stability():
    runs = _load("full")
    if len(runs) < 2:
        return
    ch = load_channels()
    xy = _flat_pos(ch)
    cnt = np.zeros(len(ch))
    for r in runs:
        cnt[r["selected_idx"]] += 1

    fig, ax = plt.subplots(figsize=(6, 6))
    _head(ax)
    s = ax.scatter(*xy.T, c=cnt, s=220, cmap="YlOrRd", vmin=0, vmax=len(runs),
                   zorder=2, edgecolors="k", linewidths=0.4)
    for i in np.where(cnt > 0)[0]:
        ax.annotate(ch[i], xy[i], fontsize=6, ha="center", va="center", zorder=3)
    fig.colorbar(s, ax=ax, shrink=0.75,
                 label=f"seeds selecting electrode (of {len(runs)})")
    ax.set_title("channel-selection stability across seeds")
    fig.savefig(FIG_DIR / "fig3_stability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_search():
    runs = _load("full")
    if not runs or not runs[0].get("search_history"):
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for r in runs:
        h = r["search_history"]
        ep = [x["epoch"] for x in h]
        axes[0].plot(ep, [x.get("nce", np.nan) for x in h], label="train")
        axes[0].plot(ep, [x.get("val_task", np.nan) for x in h], "--",
                     label="val (inner loop)")
        axes[1].plot(ep, [x.get("n_open", np.nan) for x in h])
        axes[2].plot(ep, [x.get("lap", np.nan) for x in h])
    axes[0].set(xlabel="epoch", ylabel="InfoNCE", title="task loss")
    h0, l0 = axes[0].get_legend_handles_labels()
    axes[0].legend(h0[:2], l0[:2], fontsize=8)
    axes[1].set(xlabel="epoch", ylabel="# open gates", title=r"sparsity of $\alpha$")
    axes[2].set(xlabel="epoch", ylabel=r"$g^T L g$", title="topology penalty")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_search.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_ksweep():
    pts = []
    for p in RESULT_DIR.glob("*.json"):
        if p.name.startswith("_") or p.name.endswith("_image_metrics.json"):
            continue
        d = json.loads(p.read_text())
        if "test" not in d:
            continue
        base = re.sub(r"_seed\d+$", "", p.stem)
        if base == "full" or base.startswith("full_k") or base == "all_channels":
            pts.append((d["n_channels"], d["test"]["overall"]["top1"], "searched"))
        elif base in ("random_k",):
            pts.append((d["n_channels"], d["test"]["overall"]["top1"], "random"))
        elif base in ("posterior_k", "occipital8"):
            pts.append((d["n_channels"], d["test"]["overall"]["top1"], "posterior"))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for lab, mk in (("searched", "o-"), ("random", "s--"), ("posterior", "^--")):
        g = sorted([(k, v) for k, v, l in pts if l == lab])
        if not g:
            continue
        ks = sorted(set(k for k, _ in g))
        mu = [np.mean([v for kk, v in g if kk == k]) * 100 for k in ks]
        ax.plot(ks, mu, mk, label=lab)
    ax.axhline(0.5, color="k", ls=":", lw=1, label="chance")
    ax.set(xlabel="electrodes kept (k)", ylabel="200-way top-1 (%)",
           title="accuracy vs channel budget")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ksweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_samples(run_id=None, n=10):
    from PIL import Image
    if run_id is None:
        # pick whichever run actually has generations (most recent wins)
        cands = sorted(GEN_DIR.glob("*/manifest.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        cands = [p for p in cands if "RAW_unmapped" not in p.parent.name]
        if not cands:
            print("skip: fig_samples (no generated images yet)")
            return
        run_id = cands[0].parent.name
    d = GEN_DIR / run_id
    if not (d / "manifest.json").exists():
        print(f"skip: fig_samples ({run_id} has no manifest)")
        return
    print(f"  fig_samples using {run_id}")
    order = json.loads((d / "manifest.json").read_text())["stimulus_idx"][:n]
    m = np.load(METADATA, allow_pickle=True).item()
    gt = [TEST_IMG_DIR / c / f
          for c, f in zip(m["test_img_concepts"], m["test_img_files"])]

    fig, axes = plt.subplots(2, len(order), figsize=(1.5 * len(order), 3.4))
    for j, i in enumerate(order):
        axes[0, j].imshow(Image.open(gt[i]).convert("RGB").resize((160, 160)))
        axes[1, j].imshow(Image.open(d / f"{i:04d}.png").resize((160, 160)))
        axes[0, j].set_title(str(m["test_img_concepts"][i]).split("_", 1)[-1],
                             fontsize=6)
        for a in (axes[0, j], axes[1, j]):
            a.axis("off")
    axes[0, 0].set_ylabel("stimulus")
    fig.text(0.005, 0.72, "shown", rotation=90, va="center", fontsize=9)
    fig.text(0.005, 0.26, "decoded", rotation=90, va="center", fontsize=9)
    fig.suptitle(f"EEG -> image reconstruction ({run_id})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_samples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_graph, fig_topomap, fig_stability, fig_search, fig_ksweep,
               fig_samples):
        try:
            fn()
            print("ok:", fn.__name__)
        except Exception as e:
            print("skip:", fn.__name__, type(e).__name__, e)
