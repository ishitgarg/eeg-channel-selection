"""Electrode graph construction (methodology guide section 4.1).

The 63 electrodes carry known scalp positions, so we build a weighted graph

    A[i,j] = exp(-d(i,j)^2 / sigma^2),   A[i,j] = 0 if d(i,j) > threshold

and its combinatorial Laplacian L = D - A.

One implementation detail worth stating in the write-up: raw montage
coordinates are in metres (head radius ~0.095 m), so with sigma = 1.0 every
pair would score exp(-0.0004) ~ 1 and the graph would be uninformative. We
therefore express distances in units of the *median nearest-neighbour
electrode spacing*. sigma = 1.0 then means "one typical electrode step", and
threshold = 1.5 keeps each electrode connected to its immediate ring of
neighbours. This makes the hyper-parameters in the guide meaningful and
montage-independent.

The Laplacian quadratic form used by the inner loop expands to

    alpha^T L alpha = 0.5 * sum_ij A[i,j] (alpha_i - alpha_j)^2

so it is small when selected electrodes form spatially contiguous clusters and
large when the selection is scattered -- exactly the topology prior we want.
"""
from __future__ import annotations

import json

import numpy as np

from config import DATA_DIR


def electrode_positions(ch_names):
    """3-D scalp coordinates (metres) for the given 10-05 electrode labels."""
    import mne

    montage = mne.channels.make_standard_montage("standard_1005")
    pos = montage.get_positions()["ch_pos"]
    # montage labels are case-sensitive; build a case-insensitive lookup
    lut = {k.lower(): v for k, v in pos.items()}
    missing = [c for c in ch_names if c.lower() not in lut]
    if missing:
        raise KeyError(f"electrodes absent from standard_1005: {missing}")
    return np.stack([lut[c.lower()] for c in ch_names]).astype(np.float64)


def build_graph(ch_names, sigma: float = 1.0, threshold: float = 1.5):
    """Return (A, L, pos) for the electrode montage.

    A : (C, C) float32 weighted adjacency, zero diagonal
    L : (C, C) float32 combinatorial Laplacian D - A
    pos : (C, 3) float64 electrode coordinates in metres
    """
    pos = electrode_positions(ch_names)
    C = len(ch_names)

    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)

    # scale: median distance from an electrode to its nearest neighbour
    off = d + np.eye(C) * 1e9
    unit = float(np.median(off.min(axis=1)))
    dn = d / unit

    A = np.exp(-(dn ** 2) / (sigma ** 2))
    A[dn > threshold] = 0.0
    np.fill_diagonal(A, 0.0)
    A = 0.5 * (A + A.T)               # enforce exact symmetry

    L = np.diag(A.sum(axis=1)) - A

    return A.astype(np.float32), L.astype(np.float32), pos


def normalised_adjacency(A):
    """Symmetric GCN propagation matrix  D~^-1/2 (A + I) D~^-1/2  (Kipf & Welling)."""
    C = A.shape[0]
    A_hat = A + np.eye(C, dtype=A.dtype)
    deg = A_hat.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    return (A_hat * dinv[:, None] * dinv[None, :]).astype(np.float32)


def load_channels():
    return json.loads((DATA_DIR / "channels.json").read_text())


if __name__ == "__main__":
    ch = load_channels()
    A, L, pos = build_graph(ch)
    deg = (A > 0).sum(axis=1)
    print(f"{len(ch)} electrodes")
    print(f"edges (undirected): {int((A > 0).sum() // 2)}")
    print(f"node degree: min {deg.min()}  median {int(np.median(deg))}  max {deg.max()}")
    print(f"edge weight: min {A[A > 0].min():.3f}  max {A.max():.3f}")
    print(f"Laplacian eigenvalue range: {np.linalg.eigvalsh(L)[[0, -1]]}")
    # sanity: a spatially coherent occipital set should score lower than a
    # scattered set of the same size under alpha^T L alpha
    from config import OCCIPITAL_8
    idx = {c: i for i, c in enumerate(ch)}
    a_occ = np.zeros(len(ch), np.float32)
    for c in OCCIPITAL_8:
        a_occ[idx[c]] = 1.0
    rng = np.random.default_rng(0)
    scatter = np.mean([
        (lambda a: a @ L @ a)(
            np.eye(len(ch), dtype=np.float32)[rng.choice(len(ch), 8, replace=False)].sum(0))
        for _ in range(200)
    ])
    print(f"alpha^T L alpha  occipital-8: {a_occ @ L @ a_occ:.3f}   random-8 mean: {scatter:.3f}")
