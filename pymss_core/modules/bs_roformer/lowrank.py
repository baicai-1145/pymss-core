"""Post-training low-rank compression utilities (2026-12-02 campaign, docs/07 §10).

Probe-validated targets (quality cost at r64, measured on 56-window SI-SDR):
  - StaticBandMixer.to_v / to_out:  -0.038 dB   (safe)
  - MaskEstimator first layer:      -0.021 dB   (safe)
  - MaskEstimator final layer:      -7.6 dB     (DO NOT TOUCH - quality命门)

Usage:
    from pymss_core.modules.bs_roformer.lowrank import lowrank_compress_model
    model = lowrank_compress_model(model, rank=64)
    # then save the state_dict — compressed shapes are self-describing
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LowRankLinear(nn.Module):
    """W ≈ A @ B factorization as two small matmuls. Drop-in for nn.Linear(bias=False)."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.in_features, self.out_features, self.rank = in_features, out_features, rank
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)

    @classmethod
    def from_linear(cls, lin: nn.Linear, rank: int) -> "LowRankLinear":
        w = lin.weight.data.float()  # (out, in)
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        r = min(rank, u.shape[1])
        out = cls(lin.in_features, lin.out_features, r)
        # W = U S Vh = (U S) @ Vh -> A(x) = x @ Vh.T ... careful with Linear convention:
        # Linear: y = x @ W.T. So y = x @ (Vh.T @ diag(s) @ U.T) = (x @ Vh.T) @ (diag(s) @ U.T)
        out.A.weight.data = (vh[:r]).clone().to(lin.weight.dtype)            # (r, in)
        out.B.weight.data = (u[:, :r] * s[:r]).clone().to(lin.weight.dtype)   # (out, r)
        return out.to(lin.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, rank={self.rank}"


def lowrank_compress_model(model: nn.Module, rank: int = 64, *, targets=("mixer", "mask_l1")) -> nn.Module:
    """Compress probe-validated projections in-place. Returns the model for chaining."""
    from pymss_core.modules.bs_roformer.variants import StaticBandMixer

    n = 0
    if "mixer" in targets:
        for mod in model.modules():
            if isinstance(mod, StaticBandMixer):
                mod.to_v = LowRankLinear.from_linear(mod.to_v, rank)
                inner = mod.to_out[0]
                mod.to_out = nn.Sequential(LowRankLinear.from_linear(inner, rank), *list(mod.to_out)[1:])
                n += 2
    if "mask_l1" in targets:
        # MaskEstimator.to_freqs: per-band Sequential(MLP(...), GLU). The probe-validated
        # target is ONLY the first expanding Linear (dim -> hidden) inside each band MLP.
        # The final projection toward dim_in*2 is the quality命门 (-7.6 dB) — never touched.
        me = model.mask_estimators[0]
        count_me = 0
        for mlp_with_glu in me.to_freqs:
            mlp = mlp_with_glu[0]
            first = mlp[0]
            if isinstance(first, nn.Linear) and first.out_features > first.in_features:
                mlp[0] = LowRankLinear.from_linear(first, rank)
                count_me += 1
        n += count_me
    print(f"[lowrank] compressed {n} projections to rank {rank}")
    return model
