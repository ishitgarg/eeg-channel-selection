"""Template brain (fsaverage) with the 63 electrodes, the selected 16 highlighted.

    python brain_figure.py      # writes figures/paper/fig_brain_electrodes.png

Electrode positions are MNE's standard 10-05 montage, moved into fsaverage space
with MNE's built-in fsaverage transform, then projected onto the nearest point
of the cortical surface. This shows which cortex lies under each electrode on a
template brain. Individual brains differ, so treat it as approximate.

The cortex is drawn with a hand-rolled orthographic renderer (back-face culling,
painter's sort, Lambert shading) because no 3-D plotting library is installed.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import mne
import numpy as np

from config import FIG_DIR, RESULT_DIR
from graph import load_channels

OUT = FIG_DIR / "paper" / "fig_brain_electrodes.png"
RUN = "ten_search16_w6_seed0"
BLUE, INK, MUTED = "#2a78d6", "#262624", "#6b6a64"

# Desikan-Killiany (aparc) regions grouped into lobes
LOBES = {
    "occipital": ("lateraloccipital", "lingual", "cuneus", "pericalcarine"),
    "parietal": ("superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"),
    "temporal": ("superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                 "transversetemporal", "entorhinal", "parahippocampal", "temporalpole"),
    "frontal": ("superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                "precentral", "paracentral", "frontalpole"),
}
LOBE_COL = {"occipital": "#f6d98f", "parietal": "#f5b99e", "temporal": "#a9dcc6",
            "frontal": "#d9d7d0", "other": "#ebeae6"}
VIEWS = [  # title, camera direction (object -> camera), screen-up vector
    ("Back", (0, -1, 0), (0, 0, 1)),
    ("Top (front at top)", (0, 0, 1), (0, 1, 0)),
    ("Left side", (-1, 0, 0), (0, 0, 1)),
    ("Right side", (1, 0, 0), (0, 0, 1)),
]
N_ICO5 = 10242   # fsaverage vertices are icosahedral: the first 10242 form ico-5


def read_fs_surface(path):
    """FreeSurfer triangle file: magic, two text lines, counts, big-endian arrays.

    Read directly because mne.read_surface needs nibabel, which is not installed.
    """
    with open(path, "rb") as f:
        assert f.read(3) == b"\xff\xff\xfe", "not a FreeSurfer triangle surface"
        f.readline()
        f.readline()
        nv, nf = np.frombuffer(f.read(8), ">i4")
        rr = np.frombuffer(f.read(int(nv) * 12), ">f4").reshape(-1, 3).astype(np.float64)
        tris = np.frombuffer(f.read(int(nf) * 12), ">i4").reshape(-1, 3)
    return rr, tris


def load_brain(subjects_dir):
    tris = mne.surface._get_ico_surface(5)["tris"]
    verts, faces, lobes = [], [], []
    for h in ("lh", "rh"):
        rr, _ = read_fs_surface(os.path.join(subjects_dir, "fsaverage", "surf", f"{h}.pial"))
        # mne's private reader: read_labels_from_annot would also need nibabel
        annot, ctab, names = mne.label._read_annot(
            os.path.join(subjects_dir, "fsaverage", "label", f"{h}.aparc.annot"))
        region_of = {int(c[4]): n.decode() for c, n in zip(ctab, names)}
        lobe_of = {r: lobe for lobe, rs in LOBES.items() for r in rs}
        lab = np.array([lobe_of.get(region_of.get(int(a), ""), "other") for a in annot],
                       dtype=object)
        faces.append(tris + sum(len(v) for v in verts))
        verts.append(rr[:N_ICO5])
        lobes.append(lab[:N_ICO5])
    return np.vstack(verts), np.vstack(faces), np.concatenate(lobes)


def electrode_positions(ch_names, subjects_dir):
    info = mne.create_info(ch_names, 100.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"))
    head = np.array([c["loc"][:3] for c in info["chs"]])
    trans = mne.read_trans(os.path.join(os.path.dirname(mne.__file__), "data", "fsaverage",
                                        "fsaverage-trans.fif"))
    return mne.transforms.apply_trans(trans, head) * 1000.0      # head (m) -> MRI (mm)


def render(ax, title, verts, faces, face_col, elec, elec_names, sel):
    d = np.array(VIEWS_D[title], float)
    up = np.array(VIEWS_U[title], float)
    right = np.cross(up, d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    tri = verts[faces]                                            # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    vis = n @ d > 0                                              # back-face culling
    light = d + 0.35 * up
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.clip(n[vis] @ light, 0, 1)
    depth = tri[vis].mean(1) @ d
    order = np.argsort(depth)                                     # far first
    poly = np.stack([tri[vis] @ right, tri[vis] @ up], -1)[order]
    col = (face_col[vis] * shade[:, None])[order]
    ax.add_collection(PolyCollection(poly, facecolors=col, edgecolors=col, linewidths=0.15))

    centre = verts.mean(0)
    # electrodes sit on the visible side of the brain when their outward
    # direction faces the camera; a small margin keeps edge-on ones out
    facing = (elec - centre) / np.linalg.norm(elec - centre, axis=1, keepdims=True) @ d > 0.08
    xy = np.stack([elec @ right, elec @ up], 1)
    for i in np.where(facing)[0]:
        if i in sel:
            ax.scatter(*xy[i], s=230, color=BLUE, edgecolors="white", linewidths=1.2, zorder=5)
            ax.text(*xy[i], elec_names[i], fontsize=5.6, color="white", weight="bold",
                    ha="center", va="center", zorder=6)
        else:
            ax.scatter(*xy[i], s=26, color="white", edgecolors=MUTED, linewidths=0.8, zorder=4)
    allxy = np.vstack([poly.reshape(-1, 2), xy[facing]])
    pad = 8
    ax.set_xlim(allxy[:, 0].min() - pad, allxy[:, 0].max() + pad)
    ax.set_ylim(allxy[:, 1].min() - pad, allxy[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10, color=INK)


VIEWS_D = {t: d for t, d, _ in VIEWS}
VIEWS_U = {t: u for t, _, u in VIEWS}


def main():
    subjects_dir = os.path.dirname(mne.datasets.fetch_fsaverage(verbose=False))
    verts, faces, lobe = load_brain(subjects_dir)
    rgb = {k: np.array(matplotlib.colors.to_rgb(v)) for k, v in LOBE_COL.items()}
    face_lobe = lobe[faces[:, 0]]
    face_col = np.stack([rgb[l] for l in face_lobe])

    ch = load_channels()
    res = json.loads((RESULT_DIR / f"{RUN}.json").read_text())
    sel = set(res["selected_idx"])
    scalp = electrode_positions(ch, subjects_dir)
    # project each electrode onto the nearest cortical vertex, lifted 3 mm outwards
    near = np.argmin(((scalp[:, None, :] - verts[None]) ** 2).sum(-1), axis=1)
    centre = verts.mean(0)
    out = verts[near] - centre
    elec = verts[near] + 3.0 * out / np.linalg.norm(out, axis=1, keepdims=True)

    print("lobe under each selected electrode (template brain, nearest cortex):")
    for i in sorted(sel, key=lambda i: ch[i]):
        print(f"  {ch[i]:5s} {lobe[near[i]]}")

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (title, _, _) in zip(axes.flat, VIEWS):
        render(ax, title, verts, faces, face_col, elec, ch, sel)
    handles = [Line2D([], [], marker="o", ls="", ms=11, color=BLUE, mec="white",
                      label="selected electrode (16)"),
               Line2D([], [], marker="o", ls="", ms=5, color="white", mec=MUTED,
                      label="not selected (47)")]
    handles += [Patch(fc=LOBE_COL[k], ec="none", label=f"{k} lobe")
                for k in ("occipital", "parietal", "temporal", "frontal")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT, dpi=250, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
