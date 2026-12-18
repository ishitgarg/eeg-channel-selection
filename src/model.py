"""Model: channel gate -> GCN -> STC attention -> conformer encoder -> z_eeg.

The order follows the training algorithm in section 5.4 of the guide:

    z = encoder(attention(gcn(x * mask, A)))

Masking before the GCN matters for deployment honesty: an unselected electrode
contributes exactly zero to every downstream computation, so the trained model
really can run on a k-electrode cap.

Deviation from the guide, section 4.3
    The guide writes `mask = gumbel_softmax(alpha, hard=True)`. Applied to a
    length-C score vector, torch's gumbel_softmax returns a *one-hot* vector --
    it would keep exactly one electrode, not k of them. The construct that
    gives independent per-channel binary gates is the binary concrete / Gumbel-
    sigmoid relaxation, which is what ChannelGate implements. Sparsity is then
    driven by the L1 + Laplacian penalties, and the final selection is the
    top-k of alpha, as section 5.4 prescribes.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------- gating ----
class ChannelGate(nn.Module):
    """Learnable per-electrode architecture parameters alpha and their mask.

    Modes
        soft/search : Gumbel-sigmoid sample with straight-through hard rounding
        fixed       : a frozen 0/1 mask (retraining, or any baseline that has a
                      predetermined electrode set)
    """

    def __init__(self, n_channels: int, k: int):
        super().__init__()
        self.n_channels = n_channels
        self.k = k
        # Start every gate *open* (sigmoid(1.0) = 0.73 > 0.5) with a little jitter
        # to break ties. Initialising at 0 would put every gate exactly on the
        # 0.5 rounding boundary, so the straight-through mask would come out all
        # zeros at eval time and nothing would train.
        self.alpha = nn.Parameter(torch.full((n_channels,), 1.0)
                                  + 0.01 * torch.randn(n_channels))
        self.register_buffer("fixed_mask", torch.ones(n_channels))
        self.frozen = False

    # -- selection ----------------------------------------------------------
    def freeze_topk(self, k: int | None = None):
        """Binarise: keep the k electrodes with the largest alpha."""
        k = k or self.k
        idx = torch.topk(self.alpha.detach(), k).indices
        m = torch.zeros_like(self.fixed_mask)
        m[idx] = 1.0
        self.fixed_mask.copy_(m)
        self.frozen = True
        return sorted(idx.tolist())

    def set_fixed(self, channel_idx):
        m = torch.zeros_like(self.fixed_mask)
        m[torch.as_tensor(list(channel_idx), dtype=torch.long)] = 1.0
        self.fixed_mask.copy_(m)
        self.frozen = True
        return sorted(list(channel_idx))

    @property
    def selected(self):
        return torch.nonzero(self.fixed_mask > 0).flatten().tolist()

    # -- forward ------------------------------------------------------------
    def forward(self, tau: float = 1.0, sample: bool = True):
        """Return a (C,) mask in [0, 1]."""
        if self.frozen:
            return self.fixed_mask

        if sample and self.training:
            # binary concrete: logistic noise on the logits, then sigmoid/tau
            u = torch.rand_like(self.alpha).clamp_(1e-6, 1 - 1e-6)
            logistic = torch.log(u) - torch.log1p(-u)
            soft = torch.sigmoid((self.alpha + logistic) / tau)
        else:
            soft = torch.sigmoid(self.alpha / tau)

        hard = (soft > 0.5).to(soft.dtype)
        return hard + soft - soft.detach()      # straight-through estimator


# ------------------------------------------------------------------ gcn ----
class GCNStack(nn.Module):
    """Kipf & Welling propagation over the electrode graph, applied at every
    time step so the temporal axis survives into the attention module."""

    def __init__(self, a_hat: np.ndarray, in_dim: int, hidden: int, layers: int,
                 dropout: float, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.register_buffer("a_hat", torch.from_numpy(a_hat))
        dims = [in_dim] + [hidden] * layers
        self.lins = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dims[i + 1]) for i in range(layers))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        """h: (B, C, F, T) -> (B, C, hidden, T)"""
        B, C, _, T = h.shape
        h = h.permute(0, 3, 1, 2)                       # (B, T, C, F)
        for lin, norm in zip(self.lins, self.norms):
            h = lin(h)
            if self.enabled:                            # ablation 4 turns this
                # flatten (B, T) so propagation is one batched matmul rather
                # than a 4-index einsum, which the backend handles better
                h = torch.matmul(self.a_hat, h.reshape(B * T, C, -1)
                                 ).view(B, T, C, -1)
            h = self.drop(F.gelu(norm(h)))
        return h.permute(0, 2, 3, 1)                    # (B, C, hidden, T)


# ------------------------------------------------------- stc attention -----
class STCAttention(nn.Module):
    """Factorised spatial / temporal / channel attention over a (B, C, F, T) map.

    Kept factorised rather than joint: a full (C*T) x (C*T) attention at
    batch 512 does not fit in 6 GB, and the factorised form still gives the
    three interactions the guide asks for.
    """

    def __init__(self, dim: int, n_heads: int, n_channels: int, n_times: int,
                 dropout: float, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        if not enabled:
            return
        self.ch_se = nn.Sequential(                       # channel attention
            nn.Linear(n_channels, max(n_channels // 4, 8)), nn.GELU(),
            nn.Linear(max(n_channels // 4, 8), n_channels))
        self.sp_norm = nn.LayerNorm(dim)                  # spatial attention
        self.sp_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout,
                                             batch_first=True)
        self.tp_norm = nn.LayerNorm(dim)                  # temporal attention
        self.tp_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout,
                                             batch_first=True)

    def forward(self, h, mask=None):
        """h: (B, C, F, T); mask: (C,) so dead electrodes stay dead."""
        if not self.enabled:
            return h
        B, C, Fd, T = h.shape

        # -- channel attention: which selected electrodes matter for this trial
        w = self.ch_se(h.mean(dim=(2, 3)))                       # (B, C)
        if mask is not None:
            w = w.masked_fill(mask[None, :] <= 0, -1e4)
        h = h * torch.sigmoid(w)[:, :, None, None]

        # -- spatial attention: cross-electrode structure (tokens = electrodes)
        s = h.mean(dim=3)                                        # (B, C, F)
        # an all-True key_padding_mask makes softmax return NaN, so only pad
        # when at least one electrode is still open
        kpm = None
        if mask is not None and (mask > 0).any():
            kpm = (mask <= 0)[None, :].expand(B, C)
        a, _ = self.sp_attn(*(self.sp_norm(s),) * 3, key_padding_mask=kpm,
                            need_weights=False)
        if mask is not None:
            a = a * mask[None, :, None]
        h = h + a[:, :, :, None]

        # -- temporal attention: which post-stimulus windows carry the signal
        t = h.mean(dim=1).transpose(1, 2)                        # (B, T, F)
        b, _ = self.tp_attn(*(self.tp_norm(t),) * 3, need_weights=False)
        h = h + b.transpose(1, 2)[:, None, :, :]
        return h


# -------------------------------------------------------------- encoder ----
class EEGEncoder(nn.Module):
    """Conformer-style head: temporal conv front-end already applied upstream;
    here we fuse the electrode axis and run a small transformer over time."""

    def __init__(self, n_channels, feat_dim, n_times, d_model, n_heads,
                 n_layers, dropout, out_dim, n_subjects):
        super().__init__()
        self.proj = nn.Linear(n_channels * feat_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_times, d_model) * 0.02)
        self.subj = nn.Embedding(n_subjects, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)

        def _head():
            return nn.Sequential(
                nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model * 2, out_dim))

        # Two heads on a shared trunk, because one vector cannot serve both
        # objectives. InfoNCE constrains only relative angles, so a retrieval
        # embedding is free to sit anywhere -- and measurably does, ending up
        # orthogonal to the CLIP manifold, which the frozen diffusion decoder
        # cannot read. Forcing one vector to do both trades the two off against
        # each other (measured: pushing cos-to-mean from 0.01 towards 0.62 costs
        # roughly a third of retrieval accuracy). Separate projections let each
        # specialise while sharing all the EEG encoding work.
        self.head = _head()          # z_ret: normalised, InfoNCE
        self.gen_head = _head()      # z_gen: unnormalised, regressed onto CLIP

    def forward(self, h, subj, want_gen: bool = False):
        """h: (B, C, F, T) -> z_ret (B, out_dim), and z_gen if requested."""
        B, C, Fd, T = h.shape
        x = h.permute(0, 3, 1, 2).reshape(B, T, C * Fd)
        x = self.proj(x) + self.pos[:, :T] + self.subj(subj)[:, None, :]
        x = self.tf(x)
        x = self.norm(x.mean(dim=1))
        z = self.head(x)
        return (z, self.gen_head(x)) if want_gen else (z, None)


# ---------------------------------------------------------------- model ----
class EEG2CLIP(nn.Module):
    def __init__(self, cfg, a_hat: np.ndarray, n_subjects: int = 10):
        super().__init__()
        # input length depends on where the epoch is cropped: the full epoch is
        # 100 samples (-0.2 s .. 0.79 s), and cropping to stimulus onset drops
        # the first 20
        C, T = a_hat.shape[0], 100 - getattr(cfg, "crop_from", 0)
        pool = getattr(cfg, "pool", 5)

        self.gate = ChannelGate(C, cfg.k)

        # Per-electrode temporal convolution front-end, as a 2-D convolution
        # with a (1, 25) kernel: the kernel spans time only, never electrodes,
        # so weights are shared across electrodes and adding or removing one
        # changes nothing else. Expressed this way it is one efficient conv
        # rather than a 16128-sequence single-channel Conv1d.
        #
        # Pooling comes straight after the convolution, before the nonlinearity,
        # deliberately: everything downstream then runs on a 20-step tensor
        # instead of a 100-step one, which is a 5x cut in memory traffic and the
        # single biggest speedup in the model. Conv-then-average is still a
        # linear filter bank, just a smoothed and decimated one.
        #
        # No BatchNorm anywhere: it would pool statistics over the
        # (batch x electrode) axis, letting discarded electrodes influence kept
        # ones through the batch statistics. The GCN's LayerNorm normalises each
        # electrode independently instead, which keeps the masked model exactly
        # equivalent to one that never saw the discarded electrodes.
        self.temporal = nn.Sequential(
            nn.Conv2d(1, 40, kernel_size=(1, 25), padding=(0, 12)),
            nn.AvgPool2d((1, pool)), nn.GELU(), nn.Dropout(cfg.dropout))
        t_out = T // pool

        self.gcn = GCNStack(a_hat, 40, cfg.gcn_hidden, cfg.gcn_layers,
                            cfg.dropout, enabled=cfg.use_gcn)
        self.stc = STCAttention(cfg.gcn_hidden, 4, C, t_out, cfg.dropout,
                                enabled=cfg.use_stc_attention)
        self.encoder = EEGEncoder(C, cfg.gcn_hidden, t_out, cfg.d_model,
                                  cfg.n_heads, cfg.n_transformer_layers,
                                  cfg.dropout, cfg.latent_dim, n_subjects)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / cfg.temperature_init)))

    def arch_parameters(self):
        return [self.gate.alpha]

    def weight_parameters(self):
        alpha = id(self.gate.alpha)
        return [p for p in self.parameters() if id(p) != alpha]

    def forward(self, x, subj, tau: float = 1.0, sample: bool = True,
                want_gen: bool = False):
        """x: (B, C, T) -> z_eeg (B, latent_dim), mask (C,)"""
        B, C, T = x.shape
        mask = self.gate(tau=tau, sample=sample)
        x = x * mask[None, :, None]

        # (B, 1, C, T) -> (B, 40, C, T/5) -> (B, C, 40, T/5)
        h = self.temporal(x.unsqueeze(1)).permute(0, 2, 1, 3)
        h = h * mask[None, :, None, None]        # conv bias can revive a dead
                                                 # electrode; re-zero it
        h = self.gcn(h)
        h = h * mask[None, :, None, None]
        h = self.stc(h, mask=mask)
        h = h * mask[None, :, None, None]
        z, z_gen = self.encoder(h, subj, want_gen=want_gen)
        return (z, mask, z_gen) if want_gen else (z, mask)
