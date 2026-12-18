"""Central configuration for the EEG channel-selection pipeline.

Everything that a run depends on lives here so that a config dict can be
serialised into the results JSON alongside the metrics.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The xet transfer backend hangs indefinitely on large weight files on this
# machine (connection opens, no bytes move, no timeout). Force the plain HTTP
# downloader for every script that imports this module.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# transformers 5.x materialises weights on a thread pool, which intermittently
# dies with a Windows access violation (0xC0000005) while loading IP-Adapter's
# CLIP image encoder. Loading serially costs a second or two and never crashes.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

# ---------------------------------------------------------------- paths ----
RAW_DIR = ROOT / "official"
def _discover_subjects():
    """Every THINGS-EEG2 subject available on disk: a raw 63-channel folder in
    official/ or prepared arrays in data/ (so the raw download can be deleted
    after data_prep.py). Falls back to all ten subjects of the dataset."""
    raw = {p.name.split("__")[0] for p in RAW_DIR.glob("sub-*__63_channels") if p.is_dir()}
    prepared = {p.stem.replace("eeg_train_", "")
                for p in (ROOT / "data").glob("eeg_train_sub-*.npy")}
    return sorted(raw | prepared) or [f"sub-{i:02d}" for i in range(1, 11)]


# every subject downloaded, in order -- data_prep.py processes all of these
ALL_SUBJECTS = _discover_subjects()

EEG_DIR = {s: RAW_DIR / f"{s}__63_channels" for s in ALL_SUBJECTS}
TRAIN_IMG_DIR = RAW_DIR / "training_images"
TEST_IMG_DIR = RAW_DIR / "test_images"
METADATA = RAW_DIR / "image_metadata.npy"

DATA_DIR = ROOT / "data"          # prepared arrays produced by data_prep.py
RUN_DIR = ROOT / "runs"           # checkpoints
RESULT_DIR = ROOT / "results"     # metric JSONs
FIG_DIR = ROOT / "figures"
GEN_DIR = ROOT / "generated"      # generated images per config

for _d in (DATA_DIR, RUN_DIR, RESULT_DIR, FIG_DIR, GEN_DIR):
    _d.mkdir(exist_ok=True)

# Subjects a run trains on by default: all ten participants, as in every
# reported result. Pass Config(subjects=...) to train on a subset.
SUBJECTS = list(ALL_SUBJECTS)

# ------------------------------------------------------------ eeg format ----
# The raw arrays carry 64 rows; the last one ('stim') is a trigger channel,
# not an electrode. We drop it and work with 63 real channels.
STIM_CHANNEL = "stim"
N_CHANNELS = 63
N_TIMES = 100          # -0.2 s .. 0.79 s at 100 Hz
SFREQ = 100.0
TMIN = -0.2

N_TRAIN_IMAGES = 16540   # 1654 concepts x 10 images
N_TEST_IMAGES = 200      # 200 concepts x 1 image
N_TRAIN_REPS = 4
N_TEST_REPS = 80

# ------------------------------------------------------------ clip target ----
# The alignment target is the CLIP ViT-H/14 image encoder that IP-Adapter for
# SD-1.5 was trained against. Using that exact checkpoint (rather than any
# ViT-H/14) means z_eeg can be fed to the frozen diffusion model directly as
# `ip_adapter_image_embeds`, with no adapter and no preprocessing mismatch.
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_IMAGE_ENCODER_SUBFOLDER = "models/image_encoder"
IP_ADAPTER_WEIGHT_SUBFOLDER = "models"
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"
# The original `runwayml` repo was pulled from the Hub, so `sd-legacy` is the
# live mirror of identical weights. We try the old id from the local cache
# first: it is already present here, and that avoids re-downloading 4 GB.
SD_MODEL = "sd-legacy/stable-diffusion-v1-5"
SD_MODEL_CACHED_ALIAS = "runwayml/stable-diffusion-v1-5"

# HF_HOME points at D:\hf_cache on this machine, but a complete SD-1.5 already
# sits in the default per-user cache from an earlier setup. Look there before
# re-downloading 4 GB.
LEGACY_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
CLIP_DIM = 1024

# A *different* CLIP is used to score generations, so the CLIP metric is not
# measuring the same space the model was trained to hit.
EVAL_CLIP_MODEL = "openai/clip-vit-base-patch32"

# ------------------------------------------------------------- splitting ----
VAL_CONCEPT_FRACTION = 0.15   # of the 1654 training concepts
SPLIT_SEED = 12345            # fixed: the train/val concept split never varies


@dataclass
class Config:
    """One experiment configuration (one row of the ablation table)."""

    name: str = "full"
    seed: int = 0
    subjects: tuple = tuple(SUBJECTS)

    # ---- channel selection -------------------------------------------------
    k: int = 16                    # channels kept after pruning (guide: 8-16)
    selection: str = "bilevel"     # bilevel | single | random | all | fixed
    fixed_channels: tuple = ()     # used when selection == "fixed"
    use_graph_laplacian: bool = True
    use_gcn: bool = True           # False -> per-channel MLP instead of GCN
    use_stc_attention: bool = True

    # ---- electrode graph ---------------------------------------------------
    graph_sigma: float = 1.0       # in units of normalised electrode distance
    graph_threshold: float = 1.5   # edges beyond this distance are cut

    # ---- model -------------------------------------------------------------
    gcn_hidden: int = 64
    gcn_layers: int = 2
    d_model: int = 256
    n_heads: int = 8
    n_transformer_layers: int = 4
    # 0.4 with weight_decay 0.05, not the guide's lighter regularisation:
    # measured on the 63-electrode model, dropout 0.25 / wd 1e-4 peaks at 15.0%
    # top-1 by epoch 40 and then *decays* to 11.75% by epoch 120, while
    # 0.4 / 0.05 reaches the same 15.0% and holds it flat. A stable curve means
    # the reported number is the final epoch rather than an early-stopped one
    # chosen on the test set.
    dropout: float = 0.4
    latent_dim: int = CLIP_DIM

    # ---- accuracy improvements (each independently ablatable) ---------------
    # Index into the 100-sample epoch at which the input starts. The epoch runs
    # -0.2 s .. 0.79 s, so index 20 is stimulus onset: everything before it is
    # recorded *before the image appears* and is guaranteed to carry no
    # stimulus information, i.e. 20% of every input is pure noise.
    crop_from: int = 0
    # Temporal pooling factor after the convolution. 5 gives 50 ms bins, which
    # is coarse relative to the P1/N1 visual components; 2 gives 20 ms bins and
    # preserves the fine detail that top-1 discrimination needs.
    pool: int = 5
    # Exclude other images of the *same concept* from the InfoNCE denominator.
    # Their CLIP targets sit at cosine 0.704 (vs 0.371 across concepts), so the
    # loss otherwise demands the model separate near-identical targets.
    mask_same_concept: bool = False
    # Test-time augmentation: encode this many random repetition subsets and
    # average the embeddings, instead of a single all-80-trial average.
    tta: int = 1

    # ---- losses ------------------------------------------------------------
    lambda_mse: float = 1.0        # weight on MSE-to-CLIP alongside InfoNCE
    # Regression onto the *unnormalised* CLIP embedding. InfoNCE alone fixes
    # only relative angles, leaving z_eeg orthogonal to the CLIP manifold
    # (cos 0.01 with the dataset mean vs 0.62 for real embeddings), which makes
    # the frozen diffusion decoder render the wrong object. Retrieval does not
    # care; generation does. 0 reproduces the original behaviour.
    lambda_anchor: float = 0.0
    # Distillation from a model trained on more electrodes. The teacher sees the
    # full 63-channel input during *training only*; the student is pulled
    # towards the teacher's (cleaner) embedding of the same trial, so it learns
    # what the missing electrodes would have said where its own k can predict
    # it. At test time only the student runs, on its k electrodes alone.
    kd_teacher: str = ""           # run_id of the teacher checkpoint in runs/
    lambda_kd: float = 0.0         # weight on (1 - cos(student, teacher))
    lambda_l1: float = 0.01        # alpha sparsity           (doc: lambda2)
    lambda_lap: float = 0.001      # graph Laplacian topology (doc: lambda3)
    temperature_init: float = 0.07 # InfoNCE learnable temperature

    # ---- gumbel ------------------------------------------------------------
    tau_start: float = 1.0
    tau_end: float = 0.1

    # ---- optimisation ------------------------------------------------------
    # Averaging repetitions makes an epoch 28120 samples (109 steps at batch
    # 256, ~11 s), so epochs are cheap and the budget is set by how long the
    # curves take to settle: test accuracy is still at chance after 6 epochs and
    # only plateaus around 60-80.
    search_epochs: int = 30
    retrain_epochs: int = 80
    batch_size: int = 256      # tuned to fit the 6 GB card with AMP on
    # The guide's 1e-4 leaves the training InfoNCE pinned at ln(batch); the
    # model fits a single batch fine at that rate but learns nothing from the
    # stream. 3e-4 with a OneCycle schedule is what actually trains it.
    lr_w: float = 3e-4
    # Raised from the guide's 3e-4: with repetitions averaged there are only
    # ~109 steps per epoch, so alpha gets ~2400 updates across the whole search.
    # At 3e-4 Adam that is too little travel for the scores to separate.
    lr_alpha: float = 1e-3
    weight_decay: float = 0.05     # see the dropout note above
    warmup_epochs: int = 8         # epochs before alpha starts updating
    grad_clip: float = 1.0
    amp: bool = True
    num_workers: int = 0

    # ---- generation --------------------------------------------------------
    generate_images: bool = False
    n_gen_per_image: int = 1

    def to_dict(self):
        return asdict(self)

    @property
    def run_id(self) -> str:
        return f"{self.name}_seed{self.seed}"


# Sensible occipital / posterior electrode sets used by the domain-knowledge
# baseline (ablation 7). Names follow the 10-05 labels present in this dataset.
OCCIPITAL_8 = ("O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8")
# 16 posterior electrodes, left/right symmetric, so the domain-knowledge
# baseline uses exactly the same channel budget k as the searched model.
POSTERIOR_16 = (
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "P2", "P4", "P6", "P8",
)
