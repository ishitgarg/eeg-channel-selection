"""Fast correctness checks. Run this before committing GPU-hours to the suite.

The one that really matters is `test_mask_invariance`: it asserts that changing
the signal on a *discarded* electrode cannot change z_eeg. If that fails, every
"we only need k electrodes" claim in the report is false, because the model
would still be reading the electrodes it says it threw away.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from config import Config
from graph import build_graph, load_channels, normalised_adjacency
from losses import alignment_loss, mask_regularisers
from model import EEG2CLIP

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build(cfg=None):
    cfg = cfg or Config()
    ch = load_channels()
    A, L, _ = build_graph(ch, cfg.graph_sigma, cfg.graph_threshold)
    m = EEG2CLIP(cfg, normalised_adjacency(A), n_subjects=len(cfg.subjects)).to(DEV)
    return cfg, m, torch.from_numpy(L).to(DEV), ch


def test_shapes():
    cfg, m, _, ch = build()
    x = torch.randn(8, len(ch), 100, device=DEV)
    s = torch.randint(0, 2, (8,), device=DEV)
    m.eval()
    z, mask = m(x, s)
    assert z.shape == (8, cfg.latent_dim), z.shape
    assert mask.shape == (len(ch),), mask.shape
    n_params = sum(p.numel() for p in m.parameters())
    print(f"  ok: z{tuple(z.shape)}  mask{tuple(mask.shape)}  "
          f"open={int(mask.sum())}/{len(ch)}  params={n_params/1e6:.2f}M")


def test_mask_invariance():
    """Discarded electrodes must have zero influence on the output."""
    cfg, m, _, ch = build()
    m.eval()
    keep = sorted(np.random.default_rng(0).choice(len(ch), cfg.k, replace=False).tolist())
    m.gate.set_fixed(keep)
    dropped = [i for i in range(len(ch)) if i not in keep]

    x = torch.randn(4, len(ch), 100, device=DEV)
    s = torch.zeros(4, dtype=torch.long, device=DEV)
    with torch.no_grad():
        z1, _ = m(x, s)
        x2 = x.clone()
        x2[:, dropped, :] = torch.randn_like(x2[:, dropped, :]) * 50.0
        z2, _ = m(x2, s)
    d = (z1 - z2).abs().max().item()
    assert d < 1e-3, f"discarded electrodes leak into the output (max dz={d})"
    print(f"  ok: kept {len(keep)} electrodes, perturbing the other "
          f"{len(dropped)} changes z by {d:.2e}")


def test_alpha_gradient():
    """The task loss must actually reach alpha, or the search is a no-op."""
    cfg, m, lap, ch = build()
    m.train()
    x = torch.randn(16, len(ch), 100, device=DEV)
    s = torch.randint(0, 2, (16,), device=DEV)
    y = torch.randn(16, cfg.latent_dim, device=DEV)
    idx = torch.arange(16, device=DEV)

    z, _ = m(x, s, tau=0.5)
    task, _ = alignment_loss(z, y, m.logit_scale, idx, cfg.lambda_mse)
    reg, stat = mask_regularisers(m.gate.alpha, lap, cfg.lambda_l1,
                                 cfg.lambda_lap, True)
    (task + reg).backward()
    g = m.gate.alpha.grad
    assert g is not None and torch.isfinite(g).all(), "alpha gradient missing/NaN"
    assert g.abs().max() > 0, "alpha gradient is identically zero"
    print(f"  ok: |grad alpha| max={g.abs().max():.3e} mean={g.abs().mean():.3e}"
          f"  L1={stat['l1']:.2f} lap={stat['lap']:.3f}")


def test_laplacian_prefers_clusters():
    """A contiguous electrode set must score lower than a scattered one."""
    from config import POSTERIOR_16
    ch = load_channels()
    _, L, _ = build_graph(ch)
    i = {c: n for n, c in enumerate(ch)}
    a = np.zeros(len(ch), np.float32)
    for c in POSTERIOR_16:
        a[i[c]] = 1.0
    contiguous = float(a @ L @ a)
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(500):
        b = np.zeros(len(ch), np.float32)
        b[rng.choice(len(ch), 16, replace=False)] = 1.0
        rand.append(float(b @ L @ b))
    assert contiguous < np.mean(rand), "Laplacian does not reward contiguity"
    print(f"  ok: posterior-16 {contiguous:.2f}  <  random-16 "
          f"{np.mean(rand):.2f} +- {np.std(rand):.2f}")


def test_regulariser_balance():
    """How hard does each term actually pull on alpha?

    The guide's lambdas were written for a different loss scale, so before
    spending GPU-hours we check that the L1 and Laplacian gradients are not
    orders of magnitude below the task gradient -- if they were, ablating them
    would change nothing and rows 1 and 2 of the ablation table would be
    indistinguishable for a boring reason.
    """
    cfg, m, lap, ch = build()
    m.train()
    g = {}
    x = torch.randn(64, len(ch), 100, device=DEV)
    s = torch.randint(0, 2, (64,), device=DEV)
    y = torch.randn(64, cfg.latent_dim, device=DEV)
    idx = torch.arange(64, device=DEV)

    # differentiate each term separately, in isolation
    z, _ = m(x, s, tau=0.5)
    task, _ = alignment_loss(z, y, m.logit_scale, idx, cfg.lambda_mse)
    g["task"] = torch.autograd.grad(task, m.gate.alpha, retain_graph=True)[0]

    # perturb alpha away from uniform, or the Laplacian gradient is exactly
    # zero by construction (a constant vector is in the null space of L)
    with torch.no_grad():
        m.gate.alpha.add_(torch.randn_like(m.gate.alpha) * 0.5)
    gate = torch.sigmoid(m.gate.alpha)
    g["l1"] = torch.autograd.grad(cfg.lambda_l1 * gate.sum(),
                                  m.gate.alpha, retain_graph=True)[0]
    g["lap"] = torch.autograd.grad(cfg.lambda_lap * (gate @ lap @ gate),
                                   m.gate.alpha)[0]

    n = {k: v.norm().item() for k, v in g.items()}
    print(f"  |grad| task={n['task']:.3e}  l1={n['l1']:.3e}  lap={n['lap']:.3e}")
    print(f"  ratios vs task:  l1={n['l1']/n['task']:.3f}  "
          f"lap={n['lap']/n['task']:.3f}")
    if n["lap"] / n["task"] < 0.01:
        print("  NOTE: topology term is <1% of the task gradient at "
              f"lambda_lap={cfg.lambda_lap}; consider raising it so ablation 2 "
              "is testing something real")
    return n


def test_memory_and_speed(bs=None):
    cfg = Config()
    bs = bs or cfg.batch_size
    _, m, lap, ch = build(cfg)
    m.train()
    opt = torch.optim.AdamW(m.weight_parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    x = torch.randn(bs, len(ch), 100, device=DEV)
    s = torch.randint(0, 2, (bs,), device=DEV)
    y = torch.randn(bs, cfg.latent_dim, device=DEV)
    idx = torch.arange(bs, device=DEV)

    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i == 2:
            torch.cuda.synchronize() if DEV == "cuda" else None
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.float16, enabled=DEV == "cuda"):
            z, _ = m(x, s)
            loss, _ = alignment_loss(z, y, m.logit_scale, idx, cfg.lambda_mse)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if DEV == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / 4
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0
    print(f"  ok: batch {bs}: {dt*1000:.0f} ms/step, peak VRAM {peak:.2f} GB")
    return peak


if __name__ == "__main__":
    print(f"device: {DEV}")
    if DEV == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB)")
    for fn in (test_shapes, test_mask_invariance, test_alpha_gradient,
               test_laplacian_prefers_clusters, test_regulariser_balance,
               test_memory_and_speed):
        print(f"\n{fn.__name__}")
        fn()
    print("\nall checks passed")
