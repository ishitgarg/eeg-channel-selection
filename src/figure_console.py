"""Render the captured console output of the verification suite as a figure.

The text is the real stdout of src/smoke_test.py, saved verbatim; only the
torch UserWarning lines are dropped. Styling imitates a terminal so the
figure reads as the snapshot it is.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "fig_console.png"

BG, FG, OK, HDR, BAR = "#1e1e1e", "#d4d4d4", "#4ec9b0", "#569cd6", "#323233"


def render(text: str, title: str = "smoke_test.py  —  verification suite"):
    lines = text.rstrip("\n").split("\n")
    fig_h = 0.185 * (len(lines) + 4)
    fig, ax = plt.subplots(figsize=(7.2, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(BG)

    ax.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=BG, ec="#3c3c3c", lw=1.2))
    bar_h = 1.9 / (len(lines) + 4)
    ax.add_patch(FancyBboxPatch((0.005, 0.995 - bar_h), 0.99, bar_h,
                                boxstyle="square,pad=0", fc=BAR, ec="none"))
    for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        ax.add_patch(Circle((0.028 + i * 0.024, 0.995 - bar_h / 2), 0.0075,
                            fc=c, ec="none", transform=ax.transAxes))
    ax.text(0.5, 0.995 - bar_h / 2, title, color="#cccccc", fontsize=7.5,
            ha="center", va="center", family="monospace")

    y = 0.995 - bar_h - 0.030
    step = (0.995 - bar_h - 0.02) / (len(lines) + 1.4)
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("test_") or stripped == "all checks passed":
            colour, weight = HDR if stripped.startswith("test_") else OK, "bold"
        elif stripped.startswith("ok:"):
            colour, weight = OK, "normal"
        else:
            colour, weight = FG, "normal"
        ax.text(0.028, y, ln, color=colour, fontsize=7.4, family="monospace",
                va="top", ha="left", weight=weight)
        y -= step

    fig.savefig(OUT, dpi=200, facecolor=BG, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    src = Path(sys.argv[1])
    p = render(src.read_text(encoding="utf-8"))
    print(f"{p.name}  {p.stat().st_size / 1024:.0f} KB")
