"""Shared factorized multi-stem mask estimator with per-frame presence gating.

Designed so multi-stem BS-RoFormer and Mel-Band-RoFormer scale cleanly from 4 stems
to 53+ stems with near-O(1) parameter count and runtime while improving cross-stem
consistency and rare-stem quality:

1. Shared per-band nonlinear trunk (Layer 1 runs ONCE across all stems, O(1) in S).
2. Multi-head full-resolution complex basis GLU (K=16 bases x slot_dim=32 = 512
   total basis channels per band, O(1) in S, preserving full fine-bin GLU resolution).
3. Frequency-pooled frame-level StemPresenceGate fed back into cross-stem basis
   routing so every band sees which stems are co-active, while cleanly suppressing
   bleed in silent stems and enabling sparse inference (skipping inactive stems'
   routing, bmm, scatter_add, and iSTFT).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bands import grouped_linear, inference_tanh


class SharedMultiStemMaskEstimator(nn.Module):
    """O(1)-trunk factorized multi-stem mask head with frame-level presence gating."""

    def __init__(
        self,
        dim: int,
        dim_inputs: tuple[int, ...],
        num_stems: int,
        *,
        num_bases: int | None = None,
        slot_dim: int | None = None,
        mix_dim: int | None = None,
        presence_threshold: float = 0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.dim_inputs = tuple(int(d) for d in dim_inputs)
        self.num_bands = len(self.dim_inputs)
        self.num_stems = int(num_stems)
        self.total_out_dim = sum(self.dim_inputs)
        self.presence_threshold = float(presence_threshold)

        # Keep tiny synthetic test models compact while giving production dims (192/384)
        # K=16 full-resolution basis heads x 32 channels = 512 total basis channels.
        if num_bases is None:
            k = 16 if self.dim >= 64 else max(4, min(8, self.num_stems))
        else:
            k = int(num_bases)
        if slot_dim is None:
            r_slot = 32 if self.dim >= 64 else max(4, self.dim // 2)
        else:
            r_slot = int(slot_dim)
        self.num_bases = k
        self.slot_dim = r_slot
        self.hidden_dim = k * r_slot
        self.mix_dim = int(mix_dim if mix_dim is not None else min(self.dim, 128))

        # 1. Shared per-band Layer 1 trunk: (F, H_basis, dim) — single baddbmm for all bands!
        self.trunk_weight = nn.Parameter(torch.empty(self.num_bands, self.hidden_dim, self.dim))
        self.trunk_bias = nn.Parameter(torch.zeros(self.num_bands, self.hidden_dim))
        bound_in = 1.0 / math.sqrt(self.dim)
        nn.init.uniform_(self.trunk_weight, -bound_in, bound_in)
        nn.init.uniform_(self.trunk_bias, -bound_in, bound_in)

        # 2. Group bands by unique output width dim_in for batched multi-head basis GLU.
        #    BS-RoFormer collapses 62 bands into 6 contiguous groups; MelBand into ~15 groups.
        by_width: dict[int, list[int]] = {}
        for b_idx, d_in in enumerate(self.dim_inputs):
            by_width.setdefault(d_in, []).append(b_idx)

        self._group_widths: list[int] = []
        self._group_band_indices: list[tuple[int, ...]] = []
        self._is_contiguous_groups = True
        cursor = 0
        basis_weights = []
        basis_biases = []
        bound_slot = 1.0 / math.sqrt(self.slot_dim)
        for d_in, indices in by_width.items():
            g = len(indices)
            if indices != list(range(cursor, cursor + g)):
                self._is_contiguous_groups = False
            cursor += g
            self._group_widths.append(d_in)
            self._group_band_indices.append(tuple(indices))
            w = nn.Parameter(torch.empty(g * k, 2 * d_in, r_slot))
            b = nn.Parameter(torch.empty(g * k, 2 * d_in))
            nn.init.uniform_(w, -bound_slot, bound_slot)
            nn.init.uniform_(b, -bound_slot, bound_slot)
            basis_weights.append(w)
            basis_biases.append(b)
        self.basis_weights = nn.ParameterList(basis_weights)
        self.basis_biases = nn.ParameterList(basis_biases)

        # Precompute band index tensors (non-persistent buffers move with .to(device)).
        for gi, indices in enumerate(self._group_band_indices):
            self.register_buffer(f"_group_idx_{gi}", torch.tensor(indices, dtype=torch.long), persistent=False)

        if not self._is_contiguous_groups:
            # Map from concatenated group output order back to original band bin order.
            orig_offsets = [0]
            for d_in in self.dim_inputs:
                orig_offsets.append(orig_offsets[-1] + d_in)
            gather_cols = [0] * self.total_out_dim
            g_col = 0
            for d_in, indices in zip(self._group_widths, self._group_band_indices):
                for b_idx in indices:
                    o0 = orig_offsets[b_idx]
                    for j in range(d_in):
                        gather_cols[o0 + j] = g_col + j
                    g_col += d_in
            self.register_buffer("_out_gather_idx", torch.tensor(gather_cols, dtype=torch.long), persistent=False)

        # 3. Frame-level StemPresenceGate (pools over frequency only -> exact streaming parity!).
        p_hid = max(32, min(128, self.dim // 2))
        self.presence_fc1 = nn.Linear(self.dim * 2, p_hid)
        self.presence_fc2 = nn.Linear(p_hid, self.num_stems)
        # Initialize bias=+2.0 (sigmoid ~= 0.88) so all stems start open with strong gradients.
        nn.init.constant_(self.presence_fc2.bias, 2.0)

        # 4. Cross-stem context-conditioned basis routing (O(S_active)).
        self.mix_in = nn.Linear(self.dim, self.mix_dim)
        self.band_bias = nn.Parameter(torch.zeros(1, 1, self.num_bands, self.mix_dim))
        self.presence_to_mix = nn.Linear(self.num_stems, self.mix_dim, bias=False)
        self.mix_out = nn.Linear(self.mix_dim, self.num_stems * k)

        # Expose latest presence logits for optional auxiliary BCE training supervision.
        self.last_presence_logits: torch.Tensor | None = None

    def _select_active_stems(
        self,
        presence_gate: torch.Tensor,
        source_indices: tuple[int, ...] | None,
    ) -> tuple[torch.Tensor | None, bool]:
        """Return ``(active_idx_tensor_or_None, scatter_to_full)``."""
        if source_indices is not None:
            idx = torch.tensor(source_indices, dtype=torch.long, device=presence_gate.device)
            return idx, False
        if not self.training and self.presence_threshold > 0.0:
            active_mask = presence_gate.amax(dim=(0, 1)) > self.presence_threshold
            if not bool(active_mask.all()):
                return active_mask.nonzero(as_tuple=False).flatten(), True
        return None, False

    def forward_active(
        self,
        x: torch.Tensor,  # (B, T, F, dim)
        *,
        source_indices: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute masks ONLY for active stems, returning ``(masks_act, active_idx_or_None)``.

        When ``active_idx`` is ``None``, ``masks_act`` contains all ``num_stems`` stems.
        Avoids allocating giant ``(B, 53, T, sum_di)`` zero-filled tensors in sparse mode.
        """
        b, t, f_b, _ = x.shape
        bt = b * t
        k, r_slot = self.num_bases, self.slot_dim
        s_total = self.num_stems

        # Frame-level stem presence (frequency-pooled only -> streaming-invariant).
        ctx = torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=-1)  # (B, T, 2*dim)
        presence_logits = self.presence_fc2(F.silu(self.presence_fc1(ctx)))  # (B, T, S)
        self.last_presence_logits = presence_logits
        presence_gate = torch.sigmoid(presence_logits)  # (B, T, S)

        active_idx, scatter_to_full = self._select_active_stems(presence_gate, source_indices)
        if active_idx is not None and active_idx.numel() == 0:
            return x.new_zeros((b, 0, t, self.total_out_dim)), active_idx

        # 1. Shared per-band trunk (runs ONCE for all stems).
        h = inference_tanh(grouped_linear(x, self.trunk_weight, self.trunk_bias))  # (B, T, F, K*r_slot)

        # 2. Cross-stem context-conditioned routing coefficients alpha: (B, T, F, S_act, K).
        z = self.mix_in(x) + self.band_bias + self.presence_to_mix(presence_gate).unsqueeze(2)
        z = F.silu(z, inplace=not torch.is_grad_enabled())
        if active_idx is None:
            s_act = s_total
            alpha = self.mix_out(z).view(bt, f_b, s_act, k)
            gate_act = presence_gate.reshape(bt, 1, s_act, 1)
        else:
            s_act = int(active_idx.numel())
            w_act = self.mix_out.weight.view(s_total, k, self.mix_dim).index_select(0, active_idx).reshape(s_act * k, self.mix_dim)
            b_act = self.mix_out.bias.view(s_total, k).index_select(0, active_idx).reshape(s_act * k)
            alpha = F.linear(z, w_act, b_act).view(bt, f_b, s_act, k)
            gate_act = presence_gate.index_select(2, active_idx).reshape(bt, 1, s_act, 1)
        if not torch.is_grad_enabled():
            alpha.mul_(gate_act)
        else:
            alpha = alpha * gate_act

        # 3. Multi-head full-resolution complex basis GLU + per-group bmm combine.
        h_flat = h.reshape(bt, f_b, k, r_slot)
        group_outs: list[torch.Tensor] = []
        cursor = 0
        for gi, (d_in, indices) in enumerate(zip(self._group_widths, self._group_band_indices)):
            g = len(indices)
            if self._is_contiguous_groups:
                h_g = h_flat[:, cursor : cursor + g]
                a_g = alpha[:, cursor : cursor + g]
                cursor += g
            else:
                idx_t = getattr(self, f"_group_idx_{gi}")
                h_g = h_flat.index_select(1, idx_t)
                a_g = alpha.index_select(1, idx_t)
            # grouped_linear expects (..., G*K, r_slot) -> (..., G*K, 2*d_in)
            m_raw = grouped_linear(h_g.reshape(bt, g * k, r_slot), self.basis_weights[gi], self.basis_biases[gi])
            m_basis = F.glu(m_raw, dim=-1).reshape(bt * g, k, d_in)
            # Combine active stems with K full-resolution complex basis masks.
            a_bmm = a_g.reshape(bt * g, s_act, k)
            out_g = torch.bmm(a_bmm, m_basis).reshape(bt, g, s_act, d_in).transpose(1, 2).reshape(bt, s_act, g * d_in)
            group_outs.append(out_g)

        out = torch.cat(group_outs, dim=-1)  # (B*T, S_act, sum_di)
        if not self._is_contiguous_groups:
            out = out.index_select(-1, self._out_gather_idx)
        out = out.reshape(b, t, s_act, self.total_out_dim).transpose(1, 2).contiguous()  # (B, S_act, T, sum_di)
        return out, (active_idx if scatter_to_full else None)

    def forward(
        self,
        x: torch.Tensor,  # (B, T, F, dim)
        *,
        source_indices: tuple[int, ...] | None = None,
    ) -> torch.Tensor:  # (B, S_out, T, sum(dim_inputs))
        out, active_idx = self.forward_active(x, source_indices=source_indices)
        if active_idx is None:
            return out
        b, _, t, d_out = out.shape
        full = out.new_zeros((b, self.num_stems, t, d_out))
        if active_idx.numel() > 0:
            full.index_copy_(1, active_idx, out)
        return full
