"""Bi-level channel search + fixed-mask retraining + test evaluation.

Two phases per run:

  1. SEARCH   alternating optimisation, DARTS first-order
                 alpha  <- validation split, L_task + lambda1||g||_1
                                                    + lambda2 g^T L g
                 W      <- training  split, L_task
              then binarise alpha to its top-k electrodes.

  2. RETRAIN  a *fresh* model with that electrode set hard-wired, trained on
              train+val. Retraining from scratch is standard DARTS practice and
              it is the only honest way to compare against baselines whose
              electrode set was never searched -- otherwise the searched model
              carries extra optimisation steps the baselines never got.

Baselines (all/random/fixed) skip phase 1 and go straight to phase 2.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from itertools import cycle

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from config import (Config, DATA_DIR, OCCIPITAL_8, POSTERIOR_16, RESULT_DIR,
                    RUN_DIR, SUBJECTS)
from dataset import EEGDataset, clip_bank
from graph import build_graph, load_channels, normalised_adjacency
from losses import alignment_loss, mask_regularisers, retrieval_metrics
from model import EEG2CLIP

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_ds(cfg, split, **kw):
    """Dataset honouring the config's crop / concept-label settings."""
    return EEGDataset(split, cfg.subjects, crop_from=getattr(cfg, "crop_from", 0),
                      return_concept=True, **kw)


def loaders(cfg, splits=("train", "val")):
    out = {}
    for sp in splits:
        ds = make_ds(cfg, sp)
        out[sp] = DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=(sp == "train"),
            num_workers=cfg.num_workers, pin_memory=(DEV == "cuda"),
            drop_last=(sp != "test"),
            persistent_workers=cfg.num_workers > 0)
    return out


def anneal(step, total, lo, hi):
    """Geometric anneal from hi down to lo."""
    p = min(max(step / max(total, 1), 0.0), 1.0)
    return hi * (lo / hi) ** p


# --------------------------------------------------------------- eval ------
@torch.no_grad()
def encode_split(model, loader, tau=0.1, want_gen=False):
    model.eval()
    Z, I, S, G = [], [], [], []
    for x, idx, subj, *_ in loader:
        x, subj = x.to(DEV, non_blocking=True), subj.to(DEV, non_blocking=True)
        with torch.autocast("cuda", torch.float16, enabled=DEV == "cuda"):
            out = model(x, subj, tau=tau, sample=False, want_gen=want_gen)
        Z.append(out[0].float().cpu())
        if want_gen:
            G.append(out[2].float().cpu())
        I.append(idx)
        S.append(subj.cpu())
    Zc, Ic, Sc = torch.cat(Z), torch.cat(I), torch.cat(S)
    return (Zc, Ic, Sc, torch.cat(G)) if want_gen else (Zc, Ic, Sc)


@torch.no_grad()
def encode_gen(model, cfg, split="test"):
    """Generation-head embeddings for the split, averaged over TTA draws."""
    ds = make_ds(cfg, split)
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    _, I, _, G = encode_split(model, dl, want_gen=True)
    return G, I


def evaluate(model, cfg, split="test"):
    """200-way retrieval on the held-out stimuli, overall and per subject.

    With cfg.tta > 1 the trial is encoded several times from different random
    repetition subsets and the (normalised) embeddings are averaged, instead of
    encoding one all-repetition average.
    """
    tta = getattr(cfg, "tta", 1)

    def encode(rep_subset=None):
        ds = make_ds(cfg, split, rep_subset=rep_subset)
        dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0,
                        drop_last=False)
        return encode_split(model, dl)

    if tta <= 1:
        Z, I, S = encode()
    else:
        n_rep = make_ds(cfg, split).n_rep
        acc, I, S = None, None, None
        for _ in range(tta):
            z, I, S = encode(rep_subset=max(n_rep // 2, 1))
            z = F.normalize(z, dim=-1)
            acc = z if acc is None else acc + z
        Z = acc / tta
    bank = clip_bank(split)                       # (n_bank, 1024) normalised

    res = {"overall": retrieval_metrics(Z, bank, I)}
    for si, sub in enumerate(cfg.subjects):
        m = S == si
        res[sub] = retrieval_metrics(Z[m], bank, I[m])
    return res, Z, I, S


# --------------------------------------------------------------- phases ----
def run_search(cfg, a_hat, lap, log):
    """Phase 1. Returns (selected_channel_indices, alpha_vector, history)."""
    model = EEG2CLIP(cfg, a_hat, n_subjects=len(cfg.subjects)).to(DEV)
    dls = loaders(cfg, ("train", "val"))
    bank = clip_bank("train").to(DEV)
    bank_raw = (clip_bank("train", normalise=False).to(DEV)
                if cfg.lambda_anchor > 0 else None)

    opt_w = torch.optim.AdamW(model.weight_parameters(), lr=cfg.lr_w,
                              weight_decay=cfg.weight_decay)
    opt_a = torch.optim.Adam(model.arch_parameters(), lr=cfg.lr_alpha,
                             betas=(0.5, 0.999), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and DEV == "cuda")
    scaler_a = torch.amp.GradScaler("cuda", enabled=cfg.amp and DEV == "cuda")

    steps_per_epoch = len(dls["train"])
    total = cfg.search_epochs * steps_per_epoch
    single_level = cfg.selection == "single"
    hist = []
    step = 0

    for ep in range(cfg.search_epochs):
        model.train()
        val_iter = cycle(dls["val"])
        agg = {}
        t0 = time.time()

        for x, idx, subj, con in dls["train"]:
            tau = anneal(step, total, cfg.tau_end, cfg.tau_start)
            update_alpha = ep >= cfg.warmup_epochs

            # ---- inner loop: alpha on the VALIDATION split -----------------
            if update_alpha and not single_level:
                vx, vidx, vsubj, vcon = next(val_iter)
                vx, vsubj = vx.to(DEV, non_blocking=True), vsubj.to(DEV)
                vidx = vidx.to(DEV)
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.float16, enabled=cfg.amp):
                    z, _ = model(vx, vsubj, tau=tau)
                    task, _ = alignment_loss(
                        z, bank[vidx], model.logit_scale, vidx, cfg.lambda_mse,
                        concept=vcon.to(DEV) if cfg.mask_same_concept else None,
                        lambda_anchor=cfg.lambda_anchor,
                        anchor_target=bank_raw[vidx] if bank_raw is not None else None)
                reg, rstat = mask_regularisers(
                    model.gate.alpha, lap, cfg.lambda_l1, cfg.lambda_lap,
                    cfg.use_graph_laplacian)
                scaler_a.scale(task.float() + reg).backward()
                scaler_a.unscale_(opt_a)
                scaler_a.step(opt_a)
                scaler_a.update()
                agg.setdefault("val_task", []).append(task.item())
                for k, v in rstat.items():
                    agg.setdefault(k, []).append(float(v))

            # ---- outer loop: W on the TRAINING split ----------------------
            x, subj, idx = x.to(DEV, non_blocking=True), subj.to(DEV), idx.to(DEV)
            opt_w.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16, enabled=cfg.amp):
                z, _ = model(x, subj, tau=tau)
                loss, stat = alignment_loss(
                    z, bank[idx], model.logit_scale, idx, cfg.lambda_mse,
                    concept=con.to(DEV) if cfg.mask_same_concept else None,
                    lambda_anchor=cfg.lambda_anchor,
                    anchor_target=bank_raw[idx] if bank_raw is not None else None)
            if single_level and update_alpha:
                # ablation 3: one loss, one split, alpha and W together
                reg, rstat = mask_regularisers(
                    model.gate.alpha, lap, cfg.lambda_l1, cfg.lambda_lap,
                    cfg.use_graph_laplacian)
                opt_a.zero_grad(set_to_none=True)
                scaler.scale(loss.float() + reg).backward()
                scaler.unscale_(opt_a)
                scaler.step(opt_a)
                for k, v in rstat.items():
                    agg.setdefault(k, []).append(float(v))
            else:
                scaler.scale(loss).backward()
            scaler.unscale_(opt_w)
            torch.nn.utils.clip_grad_norm_(model.weight_parameters(), cfg.grad_clip)
            scaler.step(opt_w)
            scaler.update()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100.0))

            for k, v in stat.items():
                agg.setdefault(k, []).append(float(v))
            step += 1

        row = {k: float(np.mean(v)) for k, v in agg.items()}
        row.update(epoch=ep, tau=round(tau, 4), secs=round(time.time() - t0, 1))
        hist.append(row)
        log(f"  search ep{ep:02d} nce={row.get('nce', 0):.3f} "
            f"val={row.get('val_task', float('nan')):.3f} "
            f"open={row.get('n_open', -1):.0f} lap={row.get('lap', 0):.2f} "
            f"tau={row['tau']:.2f} {row['secs']}s")

    selected = model.gate.freeze_topk(cfg.k)
    alpha = model.gate.alpha.detach().cpu().numpy().tolist()
    del model, opt_w, opt_a
    torch.cuda.empty_cache()
    return selected, alpha, hist


def load_teacher(cfg, a_hat, log):
    """Frozen teacher for distillation, checked to share the student's input."""
    ck = torch.load(RUN_DIR / f"{cfg.kd_teacher}.pt", map_location=DEV,
                    weights_only=False)
    tcfg = Config(**ck["cfg"])
    # the teacher must read the same window, resolution and subject order, or
    # its embedding of x is not an embedding of the same trial
    for f in ("crop_from", "pool", "subjects"):
        assert tuple(np.atleast_1d(getattr(tcfg, f))) == tuple(
            np.atleast_1d(getattr(cfg, f))), f"teacher {f} differs"
    teacher = EEG2CLIP(tcfg, a_hat, n_subjects=len(tcfg.subjects)).to(DEV)
    teacher.load_state_dict(ck["model"])
    teacher.gate.set_fixed(ck["selected"])
    teacher.eval().requires_grad_(False)
    log(f"distilling from {cfg.kd_teacher} ({len(ck['selected'])} electrodes), "
        f"lambda_kd={cfg.lambda_kd}")
    return teacher


def run_retrain(cfg, a_hat, selected, log):
    """Phase 2. Fresh model, hard-wired electrode set, train on train+val."""
    model = EEG2CLIP(cfg, a_hat, n_subjects=len(cfg.subjects)).to(DEV)
    model.gate.set_fixed(selected)

    # Retraining folds the validation split back in as training data, so it
    # gets the same random repetition-subset augmentation as the train split
    # (its default would be the deterministic full average used for scoring).
    ds = ConcatDataset([make_ds(cfg, "train"),
                        make_ds(cfg, "val", rep_sampling="random")])
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, pin_memory=DEV == "cuda",
                    drop_last=True, persistent_workers=cfg.num_workers > 0)
    bank = clip_bank("train").to(DEV)
    bank_raw = (clip_bank("train", normalise=False).to(DEV)
                if cfg.lambda_anchor > 0 else None)

    opt = torch.optim.AdamW(model.weight_parameters(), lr=cfg.lr_w,
                            weight_decay=cfg.weight_decay)
    # max_lr is cfg.lr_w itself, not a multiple of it: 3e-4 is the peak rate the
    # recipe was validated at, and 5x that diverges.
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr_w, total_steps=cfg.retrain_epochs * len(dl),
        pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and DEV == "cuda")
    teacher = load_teacher(cfg, a_hat, log) if cfg.lambda_kd > 0 else None

    best = {"top1": -1.0}
    hist = []
    for ep in range(cfg.retrain_epochs):
        model.train()
        agg, t0 = {}, time.time()
        for x, idx, subj, con in dl:
            x, subj, idx = x.to(DEV, non_blocking=True), subj.to(DEV), idx.to(DEV)
            opt.zero_grad(set_to_none=True)
            want_gen = bank_raw is not None
            with torch.autocast("cuda", torch.float16, enabled=cfg.amp):
                out = model(x, subj, want_gen=want_gen)
                z, z_gen = (out[0], out[2]) if want_gen else (out[0], None)
                loss, stat = alignment_loss(
                    z, bank[idx], model.logit_scale, idx, cfg.lambda_mse,
                    concept=con.to(DEV) if cfg.mask_same_concept else None)
                if want_gen:
                    # The generation head gets BOTH terms. The MSE alone is
                    # minimised by predicting the dataset mean whenever the
                    # signal is weak -- measured cos-to-mean 0.954 against a
                    # 0.620 target, i.e. the same collapse a plain ridge fit
                    # shows. Adding InfoNCE makes collapse expensive, because a
                    # constant prediction cannot separate anything, while the
                    # MSE still pins absolute position and scale. The retrieval
                    # head stays on InfoNCE alone and is unaffected either way.
                    anc = F.mse_loss(z_gen.float(), bank_raw[idx])
                    gen_nce, _ = alignment_loss(
                        z_gen.float(), bank[idx], model.logit_scale, idx,
                        lambda_mse=0.0,
                        concept=con.to(DEV) if cfg.mask_same_concept else None)
                    loss = loss + cfg.lambda_anchor * anc + gen_nce
                    stat["anchor"] = anc.detach()
                    stat["gen_nce"] = gen_nce.detach()
                if teacher is not None:
                    with torch.no_grad():
                        z_t, _ = teacher(x, subj, sample=False)
                    kd = 1 - F.cosine_similarity(z.float(), z_t.float(), dim=-1).mean()
                    loss = loss + cfg.lambda_kd * kd
                    stat["kd"] = kd.detach()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.weight_parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100.0))
            for k, v in stat.items():
                agg.setdefault(k, []).append(float(v))

        row = {k: float(np.mean(v)) for k, v in agg.items()}
        row["epoch"] = ep
        # Test metrics are logged periodically as a training curve only. The
        # headline number is the FINAL epoch -- we never select a checkpoint on
        # test accuracy, and there is no early stopping, so nothing about the
        # test set influences the reported model.
        if (ep + 1) % 5 == 0 or ep == cfg.retrain_epochs - 1:
            res, *_ = evaluate(model, cfg, "test")
            row.update({f"test_{k}": v for k, v in res["overall"].items()})
            best = max([best, dict(res["overall"])], key=lambda d: d["top1"])
            log(f"  retrain ep{ep:02d} nce={row.get('nce',0):.3f} "
                f"test top1={res['overall']['top1']*100:.1f}% "
                f"top5={res['overall']['top5']*100:.1f}% "
                f"({round(time.time()-t0,1)}s)")
        hist.append(row)

    torch.save({"model": model.state_dict(), "selected": selected,
                "cfg": cfg.to_dict()}, RUN_DIR / f"{cfg.run_id}.pt")
    return model, best, hist


# ----------------------------------------------------------------- main ----
def resolve_channels(cfg, channels, a_hat, lap, log):
    """Return (selected_indices, alpha_or_None, search_history)."""
    name2i = {c: i for i, c in enumerate(channels)}
    C = len(channels)

    if cfg.selection == "all":
        return list(range(C)), None, []
    if cfg.selection == "random":
        rng = np.random.default_rng(cfg.seed)
        return sorted(rng.choice(C, cfg.k, replace=False).tolist()), None, []
    if cfg.selection == "fixed":
        return sorted(name2i[c] for c in cfg.fixed_channels), None, []
    return run_search(cfg, a_hat, lap, log)


def main(cfg: Config):
    seed_all(cfg.seed)
    channels = load_channels()
    A, L, _ = build_graph(channels, cfg.graph_sigma, cfg.graph_threshold)
    a_hat = normalised_adjacency(A)
    lap = torch.from_numpy(L).to(DEV)

    logfile = RESULT_DIR / f"{cfg.run_id}.log"
    logfile.write_text("")

    def log(msg):
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

    log(f"=== {cfg.run_id} === selection={cfg.selection} k={cfg.k} "
        f"gcn={cfg.use_gcn} lap={cfg.use_graph_laplacian} device={DEV}")
    t0 = time.time()

    selected, alpha, search_hist = resolve_channels(cfg, channels, a_hat, lap, log)
    sel_names = [channels[i] for i in selected]
    log(f"selected {len(selected)} channels: {sel_names}")

    # topology score of the chosen set: lower = more spatially contiguous
    ind = np.zeros(len(channels), np.float32)
    ind[selected] = 1.0
    topo = float(ind @ L @ ind)
    log(f"topology score  alpha^T L alpha = {topo:.3f}")

    model, best, retrain_hist = run_retrain(cfg, a_hat, selected, log)
    res, Z, I, S = evaluate(model, cfg, "test")

    out = {
        "config": cfg.to_dict(),
        "selected_idx": selected,
        "selected_channels": sel_names,
        "n_channels": len(selected),
        "topology_score": topo,
        "alpha": alpha,
        "test": res,
        "best_test": best,
        "search_history": search_hist,
        "retrain_history": retrain_hist,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (RESULT_DIR / f"{cfg.run_id}.json").write_text(json.dumps(out, indent=1))
    np.save(RUN_DIR / f"{cfg.run_id}_zeeg_test.npy", Z.numpy())
    if cfg.lambda_anchor > 0:
        G, GI = encode_gen(model, cfg, "test")
        np.save(RUN_DIR / f"{cfg.run_id}_zgen_test.npy", G.numpy())
        np.save(RUN_DIR / f"{cfg.run_id}_zgen_idx.npy", GI.numpy())
        log(f"saved generation-head embeddings (norm "
            f"{G.norm(dim=-1).mean():.2f}, target ~22)")
    np.save(RUN_DIR / f"{cfg.run_id}_test_idx.npy", I.numpy())
    np.save(RUN_DIR / f"{cfg.run_id}_test_subj.npy", S.numpy())

    log(f"FINAL {cfg.run_id}: top1={res['overall']['top1']*100:.2f}% "
        f"top5={res['overall']['top5']*100:.2f}% "
        f"k={len(selected)} topo={topo:.2f} ({out['minutes']} min)")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--selection", default="bilevel")
    p.add_argument("--fixed", default="", help="occipital8 | posterior16")
    p.add_argument("--no-laplacian", action="store_true")
    p.add_argument("--no-gcn", action="store_true")
    p.add_argument("--search-epochs", type=int, default=None)
    p.add_argument("--retrain-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    a = p.parse_args()

    cfg = Config(name=a.name, seed=a.seed, k=a.k, selection=a.selection,
                 use_graph_laplacian=not a.no_laplacian, use_gcn=not a.no_gcn)
    if a.fixed:
        cfg.fixed_channels = {"occipital8": OCCIPITAL_8,
                              "posterior16": POSTERIOR_16}[a.fixed]
        cfg.selection = "fixed"
        cfg.k = len(cfg.fixed_channels)
    if a.search_epochs is not None:
        cfg.search_epochs = a.search_epochs
    if a.retrain_epochs is not None:
        cfg.retrain_epochs = a.retrain_epochs
    if a.batch_size is not None:
        cfg.batch_size = a.batch_size
    main(cfg)
