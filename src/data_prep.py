"""Convert the raw THINGS-EEG2 pickled dicts into compact float32 memmaps.

What this does, per subject:
  1. drops the 'stim' trigger channel (64 -> 63 electrodes)
  2. splits the 1654 training concepts into train / val (concept-disjoint, so a
     validation concept never appears in training -- this matters because the
     inner loop of the bi-level search reads the validation split)
  3. z-scores each channel using statistics from that subject's *training*
     split only, then writes float32 arrays keeping the repetition axis intact

Repetitions are kept rather than averaged so the sampler can average a random
subset at train time (acts as SNR augmentation) and all 80 at test time.

Outputs land in data/ as:
    eeg_{split}_{sub}.npy      (n_images, n_reps, 63, 100) float32
    idx_{split}.npy            (n_images,) int32  -> row in the CLIP feature bank
    channels.json              ordered list of the 63 electrode names
    norm_stats.npz             per-subject per-channel mean/std
"""
from __future__ import annotations

import gc
import json

import numpy as np

from config import (
    ALL_SUBJECTS, DATA_DIR, EEG_DIR, METADATA, N_CHANNELS, N_TIMES, SPLIT_SEED,
    STIM_CHANNEL, VAL_CONCEPT_FRACTION,
)


def load_subject(sub: str, split: str):
    """Return (data, ch_names) with the stim channel removed."""
    path = EEG_DIR[sub] / f"preprocessed_eeg_{split}.npy"
    d = np.load(path, allow_pickle=True).item()
    ch_names = [str(c) for c in d["ch_names"]]
    data = d["preprocessed_eeg_data"]          # (n_img, n_rep, 64, 100) float64
    keep = [i for i, c in enumerate(ch_names) if c != STIM_CHANNEL]
    ch_names = [ch_names[i] for i in keep]
    data = data[:, :, keep, :]
    del d
    gc.collect()
    return data, ch_names


def concept_splits():
    """Concept-disjoint train/val index lists over the 16540 training images."""
    meta = np.load(METADATA, allow_pickle=True).item()
    train_concepts = np.array([str(c) for c in meta["train_img_concepts"]])
    uniq = np.array(sorted(set(train_concepts.tolist())))

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(uniq))
    n_val = int(round(VAL_CONCEPT_FRACTION * len(uniq)))
    val_concepts = set(uniq[perm[:n_val]].tolist())

    is_val = np.array([c in val_concepts for c in train_concepts])
    val_idx = np.where(is_val)[0].astype(np.int32)
    train_idx = np.where(~is_val)[0].astype(np.int32)
    return train_idx, val_idx, len(uniq), n_val


def main():
    train_idx, val_idx, n_concepts, n_val_concepts = concept_splits()
    print(f"concepts: {n_concepts} total -> {n_concepts - n_val_concepts} train "
          f"/ {n_val_concepts} val")
    print(f"images:   {len(train_idx)} train / {len(val_idx)} val / 200 test")
    np.save(DATA_DIR / "idx_train.npy", train_idx)
    np.save(DATA_DIR / "idx_val.npy", val_idx)
    np.save(DATA_DIR / "idx_test.npy", np.arange(200, dtype=np.int32))

    stats = {}
    channels = None

    for sub in ALL_SUBJECTS:
        done = all((DATA_DIR / f"eeg_{sp}_{sub}.npy").exists()
                   for sp in ("train", "val", "test"))
        if done:
            # the split is seeded and the statistics are per subject, so redoing
            # a finished subject would reproduce byte-identical files
            print(f"\n=== {sub} === already prepared, skipping")
            with np.load(DATA_DIR / "norm_stats.npz") as z:
                if f"{sub}_mean" in z:
                    stats[f"{sub}_mean"] = z[f"{sub}_mean"]
                    stats[f"{sub}_std"] = z[f"{sub}_std"]
            if channels is None:
                channels = json.loads((DATA_DIR / "channels.json").read_text())
            continue
        print(f"\n=== {sub} ===")

        # ---- training file feeds both the train and val splits -------------
        data, ch_names = load_subject(sub, "training")
        assert len(ch_names) == N_CHANNELS, (len(ch_names), N_CHANNELS)
        assert data.shape[2] == N_CHANNELS and data.shape[3] == N_TIMES
        if channels is None:
            channels = ch_names
            (DATA_DIR / "channels.json").write_text(json.dumps(channels, indent=1))
        assert ch_names == channels, "channel order differs between subjects"

        # Per-channel statistics from the TRAIN split only, accumulated in
        # chunks. Writing this as data[train_idx].std(...) materialises a 2.6 GB
        # float64 copy plus temporaries, which runs out of memory as soon as
        # anything else (a training job) is using RAM at the same time.
        n_seen = 0
        s1 = np.zeros(N_CHANNELS, np.float64)
        s2 = np.zeros(N_CHANNELS, np.float64)
        for a in range(0, len(train_idx), 1000):
            chunk = data[train_idx[a:a + 1000]]                # (m, 4, 63, 100)
            s1 += chunk.sum(axis=(0, 1, 3))
            s2 += np.square(chunk, dtype=np.float64).sum(axis=(0, 1, 3))
            n_seen += chunk.shape[0] * chunk.shape[1] * chunk.shape[3]
            del chunk
        mean = (s1 / n_seen).astype(np.float32)               # (63,)
        var = np.maximum(s2 / n_seen - (s1 / n_seen) ** 2, 0.0)
        std = np.sqrt(var).astype(np.float32)
        std[std < 1e-8] = 1.0
        stats[f"{sub}_mean"] = mean
        stats[f"{sub}_std"] = std
        print(f"  channel std range: {std.min():.4g} .. {std.max():.4g}")
        gc.collect()

        for split, idx in (("train", train_idx), ("val", val_idx)):
            out = np.lib.format.open_memmap(
                DATA_DIR / f"eeg_{split}_{sub}.npy", mode="w+", dtype=np.float32,
                shape=(len(idx), data.shape[1], N_CHANNELS, N_TIMES),
            )
            for s in range(0, len(idx), 2000):
                chunk = data[idx[s:s + 2000]].astype(np.float32)
                chunk -= mean[None, None, :, None]
                chunk /= std[None, None, :, None]
                out[s:s + len(chunk)] = chunk
            out.flush()
            print(f"  wrote eeg_{split}_{sub}.npy {out.shape}")
            del out
            gc.collect()

        del data
        gc.collect()

        # ---- test file ------------------------------------------------------
        data, _ = load_subject(sub, "test")
        out = np.lib.format.open_memmap(
            DATA_DIR / f"eeg_test_{sub}.npy", mode="w+", dtype=np.float32,
            shape=(data.shape[0], data.shape[1], N_CHANNELS, N_TIMES),
        )
        for s in range(0, data.shape[0], 25):
            chunk = data[s:s + 25].astype(np.float32)
            chunk -= mean[None, None, :, None]
            chunk /= std[None, None, :, None]
            out[s:s + len(chunk)] = chunk
        out.flush()
        print(f"  wrote eeg_test_{sub}.npy {out.shape}")
        del out, data
        gc.collect()

    np.savez(DATA_DIR / "norm_stats.npz", **stats)
    print("\ndone.")


if __name__ == "__main__":
    main()
