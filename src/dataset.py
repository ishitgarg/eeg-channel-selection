"""Datasets over the prepared memmaps.

Both subjects are pooled into a single dataset because the model is joint: one
encoder, one shared channel mask. A subject id travels with every sample so the
encoder can apply a per-subject embedding, but nothing subject-specific ever
touches the channel axis -- the selected electrode set is by construction the
same for both subjects.

Repetition handling
    train : every (image, repetition) pair is its own sample (4x the data, and
            the trial-to-trial noise acts as augmentation)
    val   : the 4 repetitions are averaged -- the inner loop needs a clean,
            low-variance signal to steer alpha with
    test  : all 80 repetitions are averaged, the standard THINGS-EEG2 protocol
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from config import DATA_DIR, SUBJECTS


def _concept_ids(split: str) -> np.ndarray:
    """Integer concept label per image of the split, aligned to idx_{split}.npy.

    Used to keep other photographs of the *same object* out of the InfoNCE
    denominator: their CLIP targets are near-identical, so treating them as
    negatives asks the model to separate things it cannot separate.
    """
    from config import METADATA

    m = np.load(METADATA, allow_pickle=True).item()
    key = "test_img_concepts" if split == "test" else "train_img_concepts"
    names = np.array([str(c) for c in m[key]])
    uniq = {c: i for i, c in enumerate(sorted(set(names.tolist())))}
    ids = np.array([uniq[c] for c in names], dtype=np.int64)
    return ids[np.load(DATA_DIR / f"idx_{split}.npy")]


class EEGDataset(Dataset):
    """split in {'train', 'val', 'test'}.

    Two things here are load-bearing and were found the hard way.

    1. Repetitions are averaged for *training* too, not just evaluation.
       Averaging n trials cancels noise but keeps the evoked response, so the
       sample's overall amplitude shrinks with n. Training on single trials
       (std ~1.01) while testing on 80-trial averages (std ~0.20) puts a 5x
       scale gap between the two, and the model scores exactly chance because
       it is evaluated in a regime it never saw.

    2. Every sample is rescaled to unit global standard deviation after
       averaging. This is a single scalar per trial, deliberately not a
       per-channel z-score: dividing each channel by its own standard
       deviation would erase the relative amplitude differences between
       electrodes, which is precisely the signal channel selection exists to
       exploit.
    """

    def __init__(self, split: str, subjects=SUBJECTS, average_reps: bool | None = None,
                 normalise: bool = True, rep_sampling: str | None = None,
                 crop_from: int = 0, return_concept: bool = False,
                 rep_subset: int | None = None):
        self.split = split
        self.subjects = list(subjects)
        self.crop_from = crop_from
        self.return_concept = return_concept
        # fixed-size repetition subset, used by test-time augmentation
        self.rep_subset = rep_subset
        self.concepts = _concept_ids(split) if return_concept else None
        self.average = True if average_reps is None else average_reps
        self.normalise = normalise
        # 'all'    -> average every repetition (deterministic; val and test)
        # 'random' -> average a random non-empty subset of the repetitions.
        #             Training only. The model sees a different average of the
        #             same stimulus on every epoch, which multiplies the
        #             effective training set and spans a range of SNRs instead
        #             of a single one -- without it the model memorises all
        #             28120 averages within ~30 epochs.
        self.rep_sampling = rep_sampling or ("random" if split == "train" else "all")

        self.img_idx = np.load(DATA_DIR / f"idx_{split}.npy")
        self.arrays = [
            np.load(DATA_DIR / f"eeg_{split}_{s}.npy", mmap_mode="r")
            for s in self.subjects
        ]
        n_img, n_rep = self.arrays[0].shape[:2]
        assert n_img == len(self.img_idx), (n_img, len(self.img_idx))
        self.n_img, self.n_rep = n_img, n_rep

        # flat index -> (subject, image, repetition)
        per_subject = n_img if self.average else n_img * n_rep
        self._per_subject = per_subject
        self._len = per_subject * len(self.subjects)

    def __len__(self):
        return self._len

    def __getitem__(self, i):
        s, r = divmod(i, self._per_subject)
        if self.average:
            img, rep = r, None
        else:
            img, rep = divmod(r, self.n_rep)

        arr = self.arrays[s]
        if rep is not None:
            x = arr[img, rep]
        elif self.rep_subset is not None:
            sel = np.random.choice(self.n_rep, min(self.rep_subset, self.n_rep),
                                   replace=False)
            x = arr[img][sel].mean(axis=0)
        elif self.rep_sampling == "random":
            n = np.random.randint(1, self.n_rep + 1)
            sel = np.random.choice(self.n_rep, n, replace=False)
            x = arr[img][sel].mean(axis=0)
        else:
            x = arr[img].mean(axis=0)
        if self.crop_from:
            x = x[:, self.crop_from:]
        x = np.ascontiguousarray(x, dtype=np.float32)
        if self.normalise:
            x = x / (x.std() + 1e-6)     # one scalar: matches train/test scale
        out = [torch.from_numpy(x),                      # (63, T) float32
               int(self.img_idx[img]),                   # row in the CLIP bank
               s]                                        # subject id
        if self.return_concept:
            out.append(int(self.concepts[img]))
        return tuple(out)


def clip_bank(split: str, normalise: bool = True) -> torch.Tensor:
    """CLIP image embeddings, indexed by the dataset's img_idx.

    normalise=True (the default) returns unit vectors, which is what InfoNCE and
    the retrieval metrics want. The anchor loss needs normalise=False: it
    regresses onto the *actual* embedding, and real CLIP vectors have norm ~22,
    so anchoring against unit-norm targets makes the term ~1500x too small to
    have any effect.
    """
    name = "clip_test.npy" if split == "test" else "clip_train.npy"
    z = torch.from_numpy(np.load(DATA_DIR / name)).float()
    return torch.nn.functional.normalize(z, dim=-1) if normalise else z


if __name__ == "__main__":
    for sp in ("train", "val", "test"):
        d = EEGDataset(sp)
        x, i, s = d[0]
        print(f"{sp:5s} n={len(d):7d}  x{tuple(x.shape)}  img_idx={i}  subj={s}  "
              f"avg_reps={d.average}  x.std={x.std():.3f}")
