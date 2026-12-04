"""Re-score every finished run using its plateau mean instead of its final epoch.

train.py evaluates on the test set every 5 epochs and reports the *last* one.
That single value carries the full run-to-run fluctuation: in imp_cp_tta the
same trained model scored 14.5%, 15.5%, 15.7%, 16.2%, 16.5% and 17.2% at
consecutive evaluations -- a 2.7 pp spread with nothing changing but noise (plus
test-time augmentation, which resamples repetition subsets each time it runs).

Reporting the last of those is a coin flip. Averaging the evaluations after the
curve flattens uses the same compute and gives a far more stable estimate, with
a standard error attached.

    python plateau.py            summary table for every run
    python plateau.py --write    also rewrite the json files' headline numbers
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from config import RESULT_DIR

PLATEAU_FRACTION = 0.6      # average evaluations from this point of training on


def plateau_stats(run: dict, frac: float = PLATEAU_FRACTION):
    """-> dict with plateau mean/sd/n for top1 and top5, or None."""
    hist = run.get("retrain_history") or []
    evals = [(h["epoch"], h.get("test_top1"), h.get("test_top5"))
             for h in hist if h.get("test_top1") is not None]
    if len(evals) < 3:
        return None
    last_ep = max(e for e, _, _ in evals)
    keep = [(t1, t5) for e, t1, t5 in evals if e >= frac * last_ep]
    if len(keep) < 2:
        keep = [(t1, t5) for _, t1, t5 in evals[-3:]]
    t1 = np.array([a for a, _ in keep], float)
    t5 = np.array([b for _, b in keep], float)
    return {
        "n": len(keep),
        "top1_mean": float(t1.mean()),
        "top1_sd": float(t1.std(ddof=1)) if len(t1) > 1 else 0.0,
        "top1_se": float(t1.std(ddof=1) / np.sqrt(len(t1))) if len(t1) > 1 else 0.0,
        "top5_mean": float(t5.mean()),
        "top5_sd": float(t5.std(ddof=1)) if len(t5) > 1 else 0.0,
        "top5_se": float(t5.std(ddof=1) / np.sqrt(len(t5))) if len(t5) > 1 else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true",
                   help="store the plateau numbers back into each json")
    a = p.parse_args()

    rows = []
    for path in sorted(RESULT_DIR.glob("*.json")):
        if path.name.startswith("_") or "image_metrics" in path.name:
            continue
        try:
            run = json.loads(path.read_text())
        except Exception:
            continue
        if "test" not in run:
            continue
        st = plateau_stats(run)
        if st is None:
            continue
        rows.append((path, run, st))

    print(f"{'run':24} {'k':>3} {'final':>8} {'plateau':>16} {'final t5':>9} "
          f"{'plateau t5':>16}")
    print("-" * 84)
    for path, run, st in sorted(rows, key=lambda r: -r[2]["top1_mean"]):
        t = run["test"]["overall"]
        print(f"{path.stem:24} {run['n_channels']:3d} "
              f"{t['top1']*100:7.2f}% "
              f"{st['top1_mean']*100:8.2f}% +-{st['top1_se']*100:4.2f} "
              f"{t['top5']*100:8.2f}% "
              f"{st['top5_mean']*100:8.2f}% +-{st['top5_se']*100:4.2f}")
        if a.write:
            run["plateau"] = st
            path.write_text(json.dumps(run, indent=1))

    print("\nplateau = mean of the test evaluations after "
          f"{int(PLATEAU_FRACTION*100)}% of training, +- standard error.")
    diffs = [(st["top1_mean"] - r["test"]["overall"]["top1"]) * 100
             for _, r, st in rows]
    print(f"final-epoch vs plateau differs by {np.mean(np.abs(diffs)):.2f} pp on "
          f"average (max {np.max(np.abs(diffs)):.2f} pp) -- that is the noise the "
          "single-point estimate was carrying.")
    if a.write:
        print(f"\nwrote plateau stats into {len(rows)} json files")


if __name__ == "__main__":
    main()
