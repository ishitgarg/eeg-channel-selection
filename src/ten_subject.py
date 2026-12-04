"""Does one electrode set decode ten people?

Everything so far is a joint model over sub-01 and sub-02. The shared-mask claim
-- one fixed electrode layout that works for everyone, which is what a real
low-cost headset needs -- rests on n=2, which is a demonstration rather than
evidence.

The per-subject comparison already showed pooling subjects *helps*: a joint
model beat per-subject models by 6.14 pp, because halving the data cost more
than specialising to one scalp gained. That predicts ten subjects should do
better still.

Runs the 16 electrodes the search already found, on all ten subjects, and
reports accuracy per subject. Epochs are reduced because an epoch now covers
five times the data: 30 epochs over 10 subjects is ~16k steps, more than the
~10k the 2-subject runs used.

    python ten_subject.py                # learned 16 electrodes
    python ten_subject.py --all63        # all 63, as the ceiling
    python ten_subject.py --random-draw 0   # 16 random electrodes, the floor

Random draws use the same generator as fair_compare.py (default_rng(1000 + d)),
so draw 0 is exactly the random set of the 2-subject fair_random16 run.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from config import ALL_SUBJECTS, Config, DATA_DIR, RESULT_DIR
from plateau import plateau_stats
import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--all63", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--random-draw", type=int, default=None,
                   help="16 random electrodes from draw d (fair_compare.py's generator)")
    p.add_argument("--k", type=int, default=16,
                   help="learned electrodes: top-k of the searched alpha")
    p.add_argument("--search", action="store_true",
                   help="run the bi-level search on all ten subjects instead of "
                        "reusing the 2-subject alpha")
    p.add_argument("--search-epochs", type=int, default=10)
    # 2 was too short over ten subjects: the training loss was still at
    # ln(batch) when alpha started moving, so the L1 term closed every gate
    # (63 -> 46 -> 0 open) before the task loss could argue for any electrode.
    p.add_argument("--search-warmup", type=int, default=2)
    p.add_argument("--alpha-from", default="full_seed0",
                   help="result whose alpha ranks the electrodes")
    p.add_argument("--kd", type=float, default=0.0,
                   help="distillation weight, teacher = ten_all63_seed0")
    a = p.parse_args()

    subs = tuple(ALL_SUBJECTS)
    print(f"subjects ({len(subs)}): {' '.join(subs)}")
    if len(subs) < 3:
        raise SystemExit("only 2 subjects prepared -- run data_prep.py first")

    # k enters the search only at the final top-k binarisation (the L1 and
    # Laplacian penalties do not depend on it), so the top-k of the saved alpha
    # is exactly the set a k-electrode search would have chosen.
    full = json.loads((RESULT_DIR / f"{a.alpha_from}.json").read_text())
    ch = json.loads((DATA_DIR / "channels.json").read_text())
    sel = tuple(ch[i] for i in np.argsort(-np.array(full["alpha"]))[:a.k])
    name = f"ten_{'all63' if a.all63 else f'k{a.k}'}"
    if a.alpha_from != "full_seed0":
        name += f"_from_{a.alpha_from}"
    if a.random_draw is not None:
        rng = np.random.default_rng(1000 + a.random_draw)
        sel = tuple(ch[i] for i in rng.choice(len(ch), 16, replace=False))
        name = f"ten_random16_d{a.random_draw}"
    if a.search:
        name = f"ten_search{a.k}"
        if a.search_warmup != 2:
            name += f"_w{a.search_warmup}"
    if a.kd:
        name += "_kd"

    cfg = Config(
        name=name,
        seed=a.seed, subjects=subs,
        k=63 if a.all63 else len(sel),
        selection="all" if a.all63 else "fixed",
        fixed_channels=() if a.all63 else sel,
        retrain_epochs=a.epochs,
        crop_from=20, pool=2, tta=8,
        kd_teacher="ten_all63_seed0" if a.kd else "", lambda_kd=a.kd,
    )
    if a.search:
        # An epoch over ten subjects is five times the steps of the 2-subject
        # search, so 10 epochs with 2 of warm-up give alpha ~1.8x the updates
        # the original 30-epoch / 8-warm-up search did.
        cfg.selection, cfg.fixed_channels, cfg.k = "bilevel", (), a.k
        cfg.search_epochs, cfg.warmup_epochs = a.search_epochs, a.search_warmup
        sel = ()
    if not a.all63 and not a.search:
        print(f"electrodes ({len(sel)}): {' '.join(sel)}")

    path = RESULT_DIR / f"{cfg.run_id}.json"
    out = json.loads(path.read_text()) if path.exists() else train.main(cfg)

    st = plateau_stats(out)
    print("\n" + "=" * 62)
    kind = ('all 63' if a.all63 else
            f'16 random (draw {a.random_draw})' if a.random_draw is not None
            else f'{a.k} learned')
    print(f"TEN SUBJECTS, {kind} electrodes")
    print("=" * 62)
    print(f"{'subject':10s} {'top-1':>9s} {'top-5':>9s}")
    print("-" * 62)
    t1 = []
    for s in subs:
        r = out["test"].get(s)
        if r:
            t1.append(r["top1"])
            print(f"{s:10s} {r['top1']*100:8.2f}% {r['top5']*100:8.2f}%")
    print("-" * 62)
    print(f"{'overall':10s} {out['test']['overall']['top1']*100:8.2f}% "
          f"{out['test']['overall']['top5']*100:8.2f}%")
    if st:
        print(f"{'plateau':10s} {st['top1_mean']*100:8.2f}% {st['top5_mean']*100:8.2f}%")
    if t1:
        print(f"\nper-subject spread: {min(t1)*100:.2f}% .. {max(t1)*100:.2f}% "
              f"(sd {np.std(t1)*100:.2f} pp)")
        print(f"every subject above chance (0.5%): {all(x > 0.005 for x in t1)}")
    print("\nreference, 2-subject joint model, same 16 electrodes: 15.68% top-1")


if __name__ == "__main__":
    main()
