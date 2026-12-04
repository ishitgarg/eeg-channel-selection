"""Task loss (EEG <-> CLIP alignment) and the mask regularisers.

Why the task loss is contrastive rather than pixel MSE against the stimulus:
the guide's L_gen = L_recon + L_perceptual + L_CLIP assumes gradients flow back
through a trainable diffusion decoder, which does not fit in 6 GB. The standard
substitute in this literature (Song et al. 2023; NICE; ATM-S) is to train the
EEG encoder to land on the frozen CLIP image embedding of the stimulus, then
generate with a frozen diffusion model at inference. Alignment quality in that
space is what determines reconstruction quality downstream, so it is a faithful
differentiable proxy for L_gen -- and it keeps the whole bi-level search cheap
enough to run 21 times.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def alignment_loss(z_eeg, z_img, logit_scale, img_idx=None, lambda_mse: float = 1.0,
                   concept=None, lambda_anchor: float = 0.0,
                   anchor_target=None):
    """Symmetric InfoNCE + MSE between EEG latents and CLIP image embeddings.

    img_idx lets us blank out false negatives: the same stimulus appears in a
    batch several times (2 subjects x 4 repetitions), and treating those copies
    as negatives would actively push apart representations that should match.

    concept, when supplied, extends that to other photographs of the same
    object. Their CLIP targets sit at cosine 0.704 against each other (vs 0.371
    across concepts), so leaving them in the denominator asks the model to
    separate two nearly identical targets -- an impossible objective that only
    injects gradient noise. They are the hardest negatives in the batch, so
    they carry disproportionate weight despite being few.
    """
    # Anchor term, computed BEFORE normalisation. InfoNCE constrains only the
    # relative angles between embeddings, never their absolute position, so a
    # model trained on it alone lands orthogonal to the region real CLIP
    # embeddings occupy (measured: cos 0.01 with the dataset mean, vs 0.62 for
    # real embeddings). Retrieval is unaffected -- it only ranks -- but the
    # frozen diffusion decoder is then handed a vector unlike anything in its
    # training distribution and produces the wrong object. Regressing onto the
    # unnormalised target pins the absolute position down, which is what
    # NICE and ATM do.
    if lambda_anchor > 0:
        # anchor_target must be the *unnormalised* CLIP embedding (norm ~22).
        # Regressing onto a unit-norm target makes this term ~1500x too small
        # to move anything.
        tgt = anchor_target if anchor_target is not None else z_img
        anchor = F.mse_loss(z_eeg, tgt)
    else:
        anchor = torch.zeros((), device=z_eeg.device)

    z_eeg = F.normalize(z_eeg, dim=-1)
    z_img = F.normalize(z_img, dim=-1)

    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * z_eeg @ z_img.t()                       # (B, B)
    B = logits.size(0)
    target = torch.arange(B, device=logits.device)

    same = None
    if img_idx is not None:
        same = img_idx[:, None] == img_idx[None, :]
    if concept is not None:
        c = concept[:, None] == concept[None, :]
        same = c if same is None else (same | c)
    if same is not None:
        same = same.clone()
        same.fill_diagonal_(False)
        logits = logits.masked_fill(same, float("-inf"))

    nce = 0.5 * (F.cross_entropy(logits, target)
                 + F.cross_entropy(logits.t(), target))
    mse = F.mse_loss(z_eeg, z_img)
    total = nce + lambda_mse * mse + lambda_anchor * anchor
    return total, {"nce": nce.detach(), "mse": mse.detach(),
                   "anchor": anchor.detach()}


def mask_regularisers(alpha, laplacian, lambda_l1: float, lambda_lap: float,
                      use_laplacian: bool = True):
    """L1 sparsity + graph-Laplacian topology penalty on the architecture params.

    Both act on sigmoid(alpha) -- the actual gate opening -- rather than on the
    raw logits. On the logits, L1 would pull alpha towards 0, which is a *fully
    open* gate (sigmoid(0) = 0.5), i.e. the penalty would fight itself. On the
    gate values, ||g||_1 genuinely counts open electrodes and g^T L g genuinely
    measures how scattered the open set is.
    """
    g = torch.sigmoid(alpha)
    l1 = g.abs().sum()
    lap = (g @ laplacian @ g) if use_laplacian else torch.zeros((), device=g.device)
    total = lambda_l1 * l1 + lambda_lap * lap
    return total, {"l1": l1.detach(), "lap": lap.detach(),
                   "n_open": (g > 0.5).sum().detach()}


@torch.no_grad()
def retrieval_metrics(z_eeg, z_bank, target_idx, ks=(1, 5)):
    """Top-k accuracy of picking the right stimulus out of the full test bank."""
    z_eeg = F.normalize(z_eeg, dim=-1)
    z_bank = F.normalize(z_bank, dim=-1)
    sim = z_eeg @ z_bank.t()                                  # (N, n_bank)
    ranks = sim.argsort(dim=-1, descending=True)
    out = {}
    for k in ks:
        hit = (ranks[:, :k] == target_idx[:, None]).any(dim=-1).float().mean()
        out[f"top{k}"] = hit.item()
    # mean rank of the correct stimulus (1 = perfect)
    pos = (ranks == target_idx[:, None]).float().argmax(dim=-1) + 1
    out["mean_rank"] = pos.float().mean().item()
    return out
