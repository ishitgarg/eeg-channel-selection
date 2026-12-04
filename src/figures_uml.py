"""Draw the four structural diagrams the report needs.

Figures 1 to 4 were previously left as written instructions for draw.io. They
are produced here instead so the document carries no placeholders: a pipeline
block diagram, and UML use case, class and sequence diagrams. Styling is kept
plain, solid strokes and flat fills, to match the data figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

BLUE, GREY, EDGE = "#dce6f2", "#e2e2e2", "#333333"
plt.rcParams.update({"font.family": "serif", "font.size": 8})


def box(ax, x, y, w, h, text, fc=BLUE, fs=8):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
        fc=fc, ec=EDGE, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, label="", ls="-", fs=7, dy=0.014):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9,
                                 lw=0.9, color=EDGE, linestyle=ls))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, label, fontsize=fs,
                ha="center", va="center", style="italic")


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ figure 1
def architecture():
    fig, ax = blank(6.4, 4.4)
    stages = [
        ("Raw EEG recording, 63 electrodes at 100 Hz", "63 x 100", BLUE),
        ("Preprocessing: trigger removal, standardisation,\nrepetition averaging", "63 x 80", BLUE),
        ("Channel gate  m = g(alpha),  binary concrete relaxation", "63 x 80", BLUE),
        ("Temporal convolution, kernel 1 x 25, 40 feature maps", "63 x 40 x 40", BLUE),
        ("Graph convolution, 2 layers over electrode adjacency", "63 x 64 x 40", BLUE),
        ("STC attention: channel, spatial and temporal", "63 x 64 x 40", BLUE),
        ("Transformer encoder, 4 layers, 8 heads,\nplus subject embedding", "256", BLUE),
        ("Projection head", "1024", BLUE),
        ("Frozen Stable Diffusion 1.5, IP-Adapter conditioning", "3 x 512 x 512", GREY),
    ]
    h, gap, top = 0.078, 0.030, 0.985
    for i, (txt, dim, fc) in enumerate(stages):
        y = top - i * (h + gap) - h
        box(ax, 0.06, y, 0.66, h, txt, fc=fc, fs=7.6)
        ax.text(0.745, y + h / 2, dim, fontsize=7, va="center", family="monospace")
        if i:
            arrow(ax, (0.39, y + h + gap), (0.39, y + h))
    ax.annotate("", xy=(0.02, 0.985), xytext=(0.02, 0.113),
                arrowprops=dict(arrowstyle="-", lw=1.0, color="#4472c4"))
    ax.text(0.005, 0.55, "trained end to end", fontsize=7, rotation=90,
            ha="center", va="center", color="#4472c4")
    ax.text(0.005, 0.055, "frozen", fontsize=7, rotation=90, ha="center",
            va="center", color="#666666")
    fig.savefig(OUT / "fig_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def usecase():
    fig, ax = blank(6.6, 3.0)
    ax.add_patch(Rectangle((0.245, 0.04), 0.755, 0.92, fc="none", ec=EDGE, lw=0.9))
    ax.text(0.62, 0.905, "EEG Channel Selection System", ha="center",
            fontsize=8.5, weight="bold")

    ax.plot([0.10], [0.56], marker="o", ms=8, mfc="white", mec=EDGE, mew=1.1)
    ax.plot([0.10, 0.10], [0.535, 0.44], color=EDGE, lw=1.1)
    ax.plot([0.055, 0.145], [0.50, 0.50], color=EDGE, lw=1.1)
    ax.plot([0.10, 0.06], [0.44, 0.365], color=EDGE, lw=1.1)
    ax.plot([0.10, 0.14], [0.44, 0.365], color=EDGE, lw=1.1)
    ax.text(0.10, 0.31, "Researcher", ha="center", fontsize=8)

    left = [("Prepare Dataset", 0.80), ("Construct Electrode Graph", 0.655),
            ("Search Electrodes", 0.51), ("Train Model", 0.355),
            ("Evaluate Retrieval", 0.16)]
    for name, y in left:
        ax.add_patch(Ellipse((0.42, y), 0.29, 0.10, fc=BLUE, ec=EDGE, lw=0.9))
        ax.text(0.42, y, name, ha="center", va="center", fontsize=7.4)
        ax.plot([0.145, 0.275], [0.505, y], color=EDGE, lw=0.8, zorder=0)

    for name, y in [("Verify Correctness", 0.655), ("Generate Images", 0.355)]:
        ax.add_patch(Ellipse((0.855, y), 0.27, 0.10, fc=BLUE, ec=EDGE, lw=0.9))
        ax.text(0.855, y, name, ha="center", va="center", fontsize=7.4)

    def stereo(p, q, label):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9,
                                     lw=0.9, color=EDGE, linestyle=(0, (4, 3))))
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, label, fontsize=6.8,
                ha="center", va="center", style="italic",
                bbox=dict(fc="white", ec="none", pad=0.8))

    stereo((0.565, 0.535), (0.720, 0.635), "<<include>>")
    stereo((0.720, 0.355), (0.567, 0.355), "<<extend>>")
    stereo((0.42, 0.406), (0.42, 0.459), "")
    ax.text(0.505, 0.4325, "<<extend>>", fontsize=6.8, ha="center", va="center",
            style="italic", bbox=dict(fc="white", ec="none", pad=0.8))
    fig.savefig(OUT / "fig_usecase.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3
def classdiag():
    fig, ax = blank(6.6, 3.9)

    def uml(x, y, w, name, attrs, meths):
        hdr = 0.062
        h = hdr + (len(attrs) + len(meths)) * 0.043 + 0.030
        ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=EDGE, lw=0.9))
        ax.add_patch(Rectangle((x, y - hdr), w, hdr, fc=BLUE, ec=EDGE, lw=0.9))
        ax.text(x + w / 2, y - hdr / 2, name, ha="center", va="center",
                fontsize=8, weight="bold")
        yy = y - hdr - 0.032
        for a in attrs:
            ax.text(x + 0.012, yy, "- " + a, fontsize=6.6, va="center")
            yy -= 0.043
        ax.plot([x, x + w], [yy + 0.014, yy + 0.014], color=EDGE, lw=0.8)
        yy -= 0.016
        for m in meths:
            ax.text(x + 0.012, yy, "+ " + m, fontsize=6.6, va="center")
            yy -= 0.043

    uml(0.02, 0.98, 0.25, "EEGDataset",
        ["split", "subjects", "arrays", "crop_from"], ["__len__()", "__getitem__()"])
    uml(0.38, 0.98, 0.28, "EEG2CLIP",
        ["gate", "temporal", "gcn", "stc", "encoder"],
        ["forward()", "arch_parameters()", "weight_parameters()"])
    uml(0.02, 0.42, 0.22, "ChannelGate",
        ["alpha", "k", "fixed_mask", "frozen"],
        ["forward()", "freeze_topk()", "set_fixed()"])
    uml(0.27, 0.42, 0.19, "GCNStack", ["a_hat", "lins", "enabled"], ["forward()"])
    uml(0.50, 0.42, 0.21, "STCAttention",
        ["ch_se", "sp_attn", "tp_attn", "enabled"], ["forward()"])
    uml(0.755, 0.42, 0.21, "EEGEncoder",
        ["proj", "pos", "subj", "tf", "head"], ["forward()"])

    ax.annotate("", xy=(0.38, 0.88), xytext=(0.27, 0.88),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=EDGE))
    ax.text(0.325, 0.90, "provides", fontsize=7, ha="center", style="italic")

    hub = (0.52, 0.544)
    for cx in (0.13, 0.365, 0.605, 0.86):
        ax.plot([hub[0], cx], [0.516, 0.42], color=EDGE, lw=0.8, zorder=0)
    ax.plot([hub[0], hub[0]], [hub[1], 0.516], color=EDGE, lw=0.8, zorder=0)
    ax.plot(*hub, marker="D", ms=6, color=EDGE)
    ax.text(0.555, 0.532, "composition", fontsize=7, style="italic")
    fig.savefig(OUT / "fig_class.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4
def sequence():
    fig, ax = blank(6.6, 3.9)
    actors = ["Researcher", "SearchLoop", "ChannelGate", "Model", "ValidationSet",
              "TrainingSet"]
    xs = [0.075, 0.250, 0.425, 0.580, 0.745, 0.918]
    for name, x in zip(actors, xs):
        ax.add_patch(Rectangle((x - 0.072, 0.945), 0.144, 0.048, fc=BLUE, ec=EDGE, lw=0.9))
        ax.text(x, 0.969, name, ha="center", va="center", fontsize=7.4)
        ax.plot([x, x], [0.945, 0.03], color=EDGE, lw=0.7, ls=(0, (3, 3)))
    X = dict(zip(actors, xs))

    ax.add_patch(Rectangle((0.160, 0.155), 0.80, 0.685, fc="none", ec="#888888", lw=0.8))
    ax.add_patch(Rectangle((0.160, 0.805), 0.128, 0.035, fc="#f2f2f2", ec="#888888", lw=0.8))
    ax.text(0.224, 0.8225, "loop  [each epoch]", ha="center", va="center", fontsize=6.8)
    ax.add_patch(Rectangle((0.178, 0.40), 0.765, 0.325, fc="none", ec="#aaaaaa", lw=0.7))
    ax.add_patch(Rectangle((0.178, 0.69), 0.152, 0.035, fc="#f2f2f2", ec="#aaaaaa", lw=0.8))
    ax.text(0.254, 0.7075, "opt  [after warmup]", ha="center", va="center", fontsize=6.8)

    msgs = [
        ("Researcher", "SearchLoop", "search()", 0.905, "-"),
        ("SearchLoop", "ChannelGate", "initialise alpha", 0.870, "-"),
        ("SearchLoop", "ChannelGate", "anneal temperature", 0.765, "-"),
        ("ValidationSet", "SearchLoop", "sample batch", 0.655, "-"),
        ("SearchLoop", "Model", "forward", 0.600, "-"),
        ("Model", "SearchLoop", "return z, mask", 0.545, (0, (4, 3))),
        ("SearchLoop", "ChannelGate", "update alpha only", 0.455, "-"),
        ("TrainingSet", "SearchLoop", "sample batch", 0.340, "-"),
        ("SearchLoop", "Model", "forward", 0.290, "-"),
        ("Model", "SearchLoop", "return z, mask", 0.240, (0, (4, 3))),
        ("SearchLoop", "Model", "update weights only", 0.190, "-"),
        ("SearchLoop", "ChannelGate", "freeze_topk(k)", 0.105, "-"),
        ("ChannelGate", "SearchLoop", "return selection", 0.048, (0, (4, 3))),
    ]
    for a, b, label, y, ls in msgs:
        x0, x1 = X[a], X[b]
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                     mutation_scale=8, lw=0.85, color=EDGE,
                                     linestyle=ls))
        ax.text((x0 + x1) / 2, y + 0.022, label, ha="center", fontsize=6.6,
                bbox=dict(fc="white", ec="none", pad=0.6))
    fig.savefig(OUT / "fig_sequence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    usecase()
    classdiag()
    sequence()
    for f in ("fig_architecture", "fig_usecase", "fig_class", "fig_sequence"):
        p = OUT / f"{f}.png"
        print(f"{p.name:24s} {p.stat().st_size / 1024:6.0f} KB")
