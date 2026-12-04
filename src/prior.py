"""Stage 2: a bridge from EEG embeddings to realistic CLIP image embeddings.

This is the component ATM [3] places between its EEG encoder and the generator
(a diffusion prior), and the one the six post-hoc mappings in clip_map.py /
ridge_map.py / anchor_study.py were trying to stand in for.

The problem it solves. z_eeg is trained with InfoNCE, which fixes only relative
angles, so z_eeg sits orthogonal to the cone real CLIP embeddings occupy (cos
0.01 with the dataset mean vs 0.62 for real ones) and IP-Adapter renders the
wrong object.

What was measured on the 10-subject 16-electrode model (val concepts):
  * the information IS linearly recoverable: a ridge map onto the *centred*
    CLIP embedding keeps ~20% test top-1 (raw z_eeg: 29%)
  * but its predictions deviate from the CLIP mean by ~6 where real embeddings
    deviate by ~17.5: EEG explains only a fraction of each image's embedding
  * a plain ATM-style epsilon-prediction prior (v1) learned to ignore the
    condition entirely (it changes the output by 0.3-2%), because a faithful
    sample of p(clip | eeg) is dominated by the variance EEG cannot predict.
    Guidance had nothing to amplify. Retrieval of its samples: chance.

Two bridges are therefore built and compared on the VAL concepts:

  mean+gain   centred ridge prediction, deviation scaled up to the real spread.
              Scaling about the mean leaves the centred direction (and so the
              discrimination) intact, while norm and angle to the mean match
              real CLIP embeddings.
  diffusion   ATM-style prior with the two standard fixes that force use of the
              condition: the condition is concatenated to the network input
              (not only added as a bias), and the network predicts the clean
              embedding x0 (as in the DALL-E 2 prior) rather than the noise.
              Classifier-free guidance then extrapolates away from the
              unconditional prediction.

Protocol, so no test information leaks in:
  * everything is fitted on the TRAIN concepts only;
  * the bridge, its ridge strength and its guidance are chosen on VAL concepts;
  * the test set is touched once, at the end.
The encoder itself was retrained on train+val, so val embeddings are not unseen
by the encoder -- they are unseen by the bridge, which is what is being chosen.

Usage
    python prior.py --run-id ten_k16_seed0
    python prior.py --run-id ten_k16_seed0 --skip-train   reuse a trained diffusion prior
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config, DATA_DIR, RESULT_DIR, RUN_DIR
from graph import build_graph, load_channels, normalised_adjacency
from model import EEG2CLIP
from train import encode_split, make_ds

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DIM = 1024


# ------------------------------------------------------------- encoding ----
@torch.no_grad()
def encode_splits(run_id: str):
    """(z, img_idx, subj) for train and val from the trained encoder, cached.

    Each sample is the deterministic average of all 4 repetitions -- the
    cleanest single-subject view of a training image, closest to the
    80-repetition test averages the bridge will be applied to.
    """
    cache = RUN_DIR / f"{run_id}_zeeg_trainval.npz"
    if cache.exists():
        d = np.load(cache)
        return {s: (torch.from_numpy(d[f"{s}_z"]), d[f"{s}_i"], d[f"{s}_s"])
                for s in ("train", "val")}

    ck = torch.load(RUN_DIR / f"{run_id}.pt", map_location=DEV, weights_only=False)
    cfg = Config(**ck["cfg"])
    A, _, _ = build_graph(load_channels())
    model = EEG2CLIP(cfg, normalised_adjacency(A), n_subjects=len(cfg.subjects)).to(DEV)
    model.load_state_dict(ck["model"])
    model.gate.set_fixed(ck["selected"])
    model.eval()

    out, save = {}, {}
    for split in ("train", "val"):
        t0 = time.time()
        ds = make_ds(cfg, split, rep_sampling="all")
        dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
        z, i, s = encode_split(model, dl)
        z = F.normalize(z, dim=-1)
        out[split] = (z, i.numpy(), s.numpy())
        save.update({f"{split}_z": z.numpy(), f"{split}_i": i.numpy(),
                     f"{split}_s": s.numpy()})
        print(f"  encoded {split}: {len(z)} samples ({time.time()-t0:.0f}s)", flush=True)
    np.savez(cache, **save)
    # hand the encoder's memory back before the prior trains on a 6 GB card
    del model
    torch.cuda.empty_cache()
    return out


def subject_average(z, idx):
    """Average the unit embeddings of every subject's response to one image."""
    order = np.unique(idx)
    zz = torch.stack([z[idx == i].mean(0) for i in order])
    return F.normalize(zz, dim=-1), order


# ------------------------------------------------- bridge A: mean + gain ----
def fit_ridge(Z, Yc, lam):
    """Closed-form ridge onto centred targets, with a bias column."""
    X = torch.cat([Z, torch.ones(len(Z), 1)], 1).double()
    A = X.t() @ X + lam * torch.eye(X.shape[1], dtype=torch.float64)
    return torch.linalg.solve(A, X.t() @ Yc.double())


def apply_ridge(W, Z):
    return (torch.cat([Z, torch.ones(len(Z), 1)], 1).double() @ W).float()


class MeanGain:
    """v = mu + gain * ridge(z):  conditional mean, spread restored to real CLIP.

    With radius set, every deviation is instead rescaled to that length
    (v = mu + radius * dev/|dev|). A single gain fitted on val over-scales the
    test set: test embeddings average 80 repetitions (val: 4), so their ridge
    predictions deviate further and a fixed gain overshoots (measured: spread 27
    vs 17.4 for real CLIP). Normalising per sample removes the dependence on
    input SNR. The radius is the mean spread of real *training* embeddings, so
    no test label is used -- but note it was introduced after that test spread
    was observed.
    """

    def __init__(self, W, mu, gain=1.0, radius=None):
        self.W, self.mu, self.gain, self.radius = W, mu, gain, radius

    def __call__(self, z):
        dev = apply_ridge(self.W, z)
        if self.radius is not None:
            return self.mu + self.radius * F.normalize(dev, dim=-1)
        return self.mu + self.gain * dev


# ------------------------------------------------- bridge B: diffusion ----
def timestep_embedding(t, dim=256):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=-1)


class Block(nn.Module):
    """Linear -> norm -> SiLU, with the time and condition embeddings added."""

    def __init__(self, d_in, d_out, d_emb, dropout):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.emb = nn.Linear(d_emb, d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, e):
        return self.drop(F.silu(self.norm(self.lin(x) + self.emb(e))))


class PriorUNet(nn.Module):
    """MLP U-Net over a 1024-d vector, after ATM's DiffusionPriorUNet.

    Down path 1024 -> 512 -> 256 -> 128, symmetric up path with skips. Time and
    condition are embedded and added in every block, and the condition is also
    concatenated to the input so the network cannot route around it. A learned
    null vector replaces the condition for classifier-free guidance.
    """

    def __init__(self, dims=(1024, 512, 256, 128), d_emb=512, dropout=0.1):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(256, d_emb), nn.SiLU(),
                                   nn.Linear(d_emb, d_emb))
        self.c_mlp = nn.Sequential(nn.Linear(DIM, d_emb), nn.SiLU(),
                                   nn.Linear(d_emb, d_emb))
        self.null_c = nn.Parameter(torch.zeros(DIM))
        self.inp = nn.Linear(2 * DIM, dims[0])
        self.down = nn.ModuleList(Block(a, b, d_emb, dropout)
                                  for a, b in zip(dims[:-1], dims[1:]))
        self.mid = Block(dims[-1], dims[-1], d_emb, dropout)
        self.up = nn.ModuleList(Block(b * 2, a, d_emb, dropout)
                                for a, b in reversed(list(zip(dims[:-1], dims[1:]))))
        self.out = nn.Linear(dims[0], DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, c, drop_mask=None):
        if drop_mask is not None:
            c = torch.where(drop_mask[:, None], self.null_c.expand_as(c), c)
        e = self.t_mlp(timestep_embedding(t)) + self.c_mlp(c)
        h = self.inp(torch.cat([x, c], -1))
        skips = []
        for blk in self.down:          # 1024 -> 512 -> 256 -> 128
            h = blk(h, e)
            skips.append(h)
        h = self.mid(h, e)
        for blk in self.up:            # cat with the mirror skip, 128 -> ... -> 1024
            h = blk(torch.cat([h, skips.pop()], -1), e)
        return self.out(h)


class Prior:
    """The network with its DDPM schedule and the data standardisation.

    Predicts the clean (standardised) embedding x0, not the noise.
    """

    def __init__(self, mu, sd, cond_scale=math.sqrt(DIM)):
        from diffusers import DDPMScheduler
        self.net = PriorUNet().to(DEV)
        self.sched = DDPMScheduler(num_train_timesteps=1000,
                                   beta_schedule="squaredcos_cap_v2",
                                   prediction_type="sample")
        self.mu, self.sd = mu.to(DEV), float(sd)
        self.cond_scale = cond_scale    # unit z_eeg -> per-dimension scale ~1

    def to_std(self, y):
        return (y - self.mu) / self.sd

    def from_std(self, y):
        return y * self.sd + self.mu

    def loss(self, y, z, p_uncond=0.1):
        x0 = self.to_std(y)
        noise = torch.randn_like(x0)
        t = torch.randint(0, self.sched.config.num_train_timesteps, (len(x0),),
                          device=DEV)
        xt = self.sched.add_noise(x0, noise, t)
        drop = torch.rand(len(x0), device=DEV) < p_uncond
        pred = self.net(xt, t, z * self.cond_scale, drop)
        return F.mse_loss(pred, x0)

    @torch.no_grad()
    def sample(self, z, guidance=5.0, steps=50, seed=0, batch=1000):
        self.net.eval()
        outs = []
        for s in range(0, len(z), batch):
            g = torch.Generator(DEV).manual_seed(seed + s)
            c = z[s:s + batch].to(DEV) * self.cond_scale
            x = torch.randn(len(c), DIM, generator=g, device=DEV)
            self.sched.set_timesteps(steps)
            uncond = torch.ones(len(c), dtype=torch.bool, device=DEV)
            for t in self.sched.timesteps:
                tt = torch.full((len(c),), int(t), device=DEV)
                p_c = self.net(x, tt, c)
                if guidance != 1.0:
                    p_u = self.net(x, tt, c, uncond)
                    p_c = p_u + guidance * (p_c - p_u)
                x = self.sched.step(p_c, t, x, generator=g).prev_sample
            outs.append(self.from_std(x).cpu())
        return torch.cat(outs)

    def state(self):
        return {"net": self.net.state_dict(), "mu": self.mu.cpu(), "sd": self.sd}


def train_prior(prior, Z, Y, epochs, batch, lr):
    opt = torch.optim.AdamW(prior.net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(Z) / batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps,
                                              pct_start=0.05)
    t0 = time.time()
    for ep in range(epochs):
        prior.net.train()
        perm = torch.randperm(len(Z))
        tot = 0.0
        for s in range(0, len(perm), batch):
            b = perm[s:s + batch]
            loss = prior.loss(Y[b].to(DEV), Z[b].to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(prior.net.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  prior ep{ep:03d} loss={tot/len(perm):.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)


# ------------------------------------------------------------- metrics ----
def embed_metrics(V, Y, mu, chunk=200):
    """How real-looking and how discriminative a set of embeddings is.

    cos(true)  cosine to the stimulus's own CLIP embedding
    cos(mean)  cosine to the training-set mean (real CLIP: ~0.62)
    pairwise   mean cosine between different outputs (real: ~0.39; higher
               means the outputs collapse towards one image)
    spread     mean distance from the CLIP mean (real: ~17.5)
    top1/top5  200-way retrieval against the true CLIP embeddings, plain cosine
    top1c      same, after subtracting the mean from both sides
    Retrieval is computed in chunks of 200 so val sits on the test's 200-way scale.
    """
    mu_dir = F.normalize(mu, dim=0)
    Vn, Yn = F.normalize(V, dim=-1), F.normalize(Y, dim=-1)
    Vc, Yc = F.normalize(V - mu, dim=-1), F.normalize(Y - mu, dim=-1)
    n = len(Vn)
    S = Vn @ Vn.t()

    def ret(A, B):
        t1 = t5 = cnt = 0
        for s in range(0, n - chunk + 1, chunk):
            sim = A[s:s + chunk] @ B[s:s + chunk].t()
            rank = (sim > sim.diag()[:, None]).sum(-1)
            t1 += (rank < 1).sum().item()
            t5 += (rank < 5).sum().item()
            cnt += chunk
        return 100 * t1 / cnt, 100 * t5 / cnt

    t1, t5 = ret(Vn, Yn)
    t1c, _ = ret(Vc, Yc)
    return {"cos_true": (Vn * Yn).sum(-1).mean().item(),
            "cos_mean": (Vn @ mu_dir).mean().item(),
            "pairwise": ((S.sum() - n) / (n * (n - 1))).item(),
            "spread": (V - mu).norm(dim=-1).mean().item(),
            "top1": t1, "top5": t5, "top1c": t1c}


HEADER = (f"{'embedding':28s} {'cos(true)':>9s} {'cos(mean)':>9s} {'pairwise':>9s} "
          f"{'spread':>7s} {'top1':>7s} {'top5':>7s} {'top1c':>7s}")


def fmt(name, m):
    return (f"{name:28s} {m['cos_true']:9.3f} {m['cos_mean']:9.3f} {m['pairwise']:9.3f} "
            f"{m['spread']:7.2f} {m['top1']:6.2f}% {m['top5']:6.2f}% {m['top1c']:6.2f}%")


def realistic(m, real, tol_mean=0.10, tol_pair=0.10):
    """Within tolerance of real CLIP embeddings on angle-to-mean and diversity."""
    return (abs(m["cos_mean"] - real["cos_mean"]) < tol_mean
            and m["pairwise"] < real["pairwise"] + tol_pair)


# ----------------------------------------------------------------- main ----
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="ten_k16_from_ten_search16_w6_seed0_kd_seed1")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--guidances", type=float, nargs="*",
                   default=[1.0, 2.0, 3.0, 5.0, 7.5, 10.0])
    p.add_argument("--lams", type=float, nargs="*", default=[0.1, 1.0, 10.0])
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", default=None,
                   help="use this bridge instead of the val-chosen one; the "
                        "val choice is still reported on test alongside it")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    print(f"=== EEG -> CLIP bridge for {a.run_id} ===", flush=True)
    enc = encode_splits(a.run_id)
    clip_train = torch.from_numpy(np.load(DATA_DIR / "clip_train.npy")).float()
    clip_test = torch.from_numpy(np.load(DATA_DIR / "clip_test.npy")).float()

    ztr, itr, _ = enc["train"]
    zva, iva, _ = enc["val"]
    # training pairs: every single-subject embedding, plus the subject-average
    # per image (the form the test embeddings are generated from)
    zavg, iavg = subject_average(ztr, itr)
    Z = torch.cat([ztr, zavg])
    Y = clip_train[np.concatenate([itr, iavg])]
    print(f"training pairs: {len(Z)} ({len(ztr)} single-subject + {len(zavg)} "
          f"subject-averaged), {len(np.unique(itr))} train images", flush=True)
    mu = clip_train[np.unique(itr)].mean(0)
    sd = (clip_train[np.unique(itr)] - mu).std().item()

    # val: subject-averaged, a fixed random 2000 images -> ten 200-way chunks
    zv, ov = subject_average(zva, iva)
    pick = np.sort(np.random.default_rng(0).choice(len(ov), 2000, replace=False))
    zv, ov = zv[pick], ov[pick]
    Yv = clip_train[ov]
    real_v = embed_metrics(Yv, Yv, mu)
    # real spread from the TRAIN images only -- the radius of the norm bridge
    radius = (clip_train[np.unique(itr)] - mu).norm(dim=-1).mean().item()

    rows, bridges = {}, {}
    print("\nVAL concepts (no bridge saw these), subject-averaged, 200-way chunks")
    print(HEADER)
    rows["raw z_eeg"] = embed_metrics(zv, Yv, mu)
    print(fmt("raw z_eeg", rows["raw z_eeg"]), flush=True)

    # ---- A: mean + gain ------------------------------------------------------
    for lam in a.lams:
        W = fit_ridge(zavg, clip_train[iavg] - mu, lam)
        pv = apply_ridge(W, zv)
        gain = real_v["spread"] / pv.norm(dim=-1).mean().item()
        for name, br in ((f"mean+gain lam={lam} g=1", MeanGain(W, mu, 1.0)),
                         (f"mean+gain lam={lam} g=real", MeanGain(W, mu, gain)),
                         (f"mean+norm lam={lam}", MeanGain(W, mu, radius=radius))):
            rows[name] = embed_metrics(br(zv), Yv, mu)
            bridges[name] = br
            print(fmt(name, rows[name]), flush=True)

    # ---- B: diffusion prior --------------------------------------------------
    prior = Prior(mu, sd)
    ckpt = RUN_DIR / f"{a.run_id}_prior.pt"
    if a.skip_train and ckpt.exists():
        prior.net.load_state_dict(
            torch.load(ckpt, map_location=DEV, weights_only=False)["net"])
    else:
        train_prior(prior, Z, Y, a.epochs, a.batch, a.lr)
        torch.save(prior.state(), ckpt)
    for g in a.guidances:
        name = f"diffusion g={g}"
        rows[name] = embed_metrics(prior.sample(zv, guidance=g), Yv, mu)
        bridges[name] = (lambda z, g=g, seed=0: prior.sample(z, guidance=g, seed=seed))
        print(fmt(name, rows[name]), flush=True)
    rows["real CLIP"] = real_v
    print(fmt("real CLIP (reference)", real_v))

    # ---- choose on val: best plain retrieval among realistic candidates -----
    ok = [k for k in bridges if realistic(rows[k], real_v)]
    if not ok:
        print("\nWARNING: no bridge is realistic on val; choosing by retrieval alone")
        ok = list(bridges)
    chosen = max(ok, key=lambda k: rows[k]["top1"])
    val_choice = chosen
    if a.force:
        chosen = a.force
        print(f"val rule chose {val_choice}; FORCED to {chosen}")
    print(f"\nchosen on val: {val_choice}   (realistic = |cos(mean) - "
          f"{real_v['cos_mean']:.3f}| < 0.10 and pairwise < "
          f"{real_v['pairwise'] + 0.10:.3f})")

    # ---- test, once -----------------------------------------------------------
    zt = torch.from_numpy(np.load(RUN_DIR / f"{a.run_id}_zeeg_test.npy")).float()
    it = np.load(RUN_DIR / f"{a.run_id}_test_idx.npy")
    zt, ot = subject_average(F.normalize(zt, dim=-1), it)
    Yt = clip_test[ot]
    out = bridges[chosen](zt)
    test_rows = {"raw z_eeg": embed_metrics(zt, Yt, mu),
                 chosen: embed_metrics(out, Yt, mu),
                 "real CLIP": embed_metrics(Yt, Yt, mu)}
    if val_choice != chosen:
        test_rows[f"{val_choice} (val rule)"] = embed_metrics(
            bridges[val_choice](zt), Yt, mu)
    print(f"\nTEST (200 stimuli, subject-averaged), bridge = {chosen}")
    print(HEADER)
    for k_, m in test_rows.items():
        print(fmt(k_, m))
    seeds_t1 = None
    if chosen.startswith("diffusion"):
        reps = [embed_metrics(bridges[chosen](zt, seed=s), Yt, mu)["top1"]
                for s in range(1, 5)] + [test_rows[chosen]["top1"]]
        seeds_t1 = reps
        print(f"test top-1 over 5 sampling seeds: {np.mean(reps):.2f} "
              f"+- {np.std(reps, ddof=1):.2f}")

    np.save(RUN_DIR / f"{a.run_id}_zprior_test.npy", out.numpy())
    np.save(RUN_DIR / f"{a.run_id}_zprior_order.npy", ot)
    (RESULT_DIR / f"{a.run_id}_prior.json").write_text(json.dumps({
        "run_id": a.run_id, "chosen": chosen, "val_rule_choice": val_choice,
        "forced": bool(a.force), "prior_epochs": a.epochs,
        "val": rows, "test": test_rows, "test_top1_over_seeds": seeds_t1},
        indent=1))
    print(f"\nsaved {a.run_id}_zprior_test.npy and results/{a.run_id}_prior.json")


if __name__ == "__main__":
    main()
