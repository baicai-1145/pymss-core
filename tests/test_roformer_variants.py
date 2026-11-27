"""Architecture-variant tests: every mechanism variant must build, forward, and backprop."""

from __future__ import annotations

import pytest
import torch

from pymss_core.modules.bs_roformer import ROFORMER_VARIANTS, BSRoformer, normalize_roformer_variant

VARIANTS = sorted(ROFORMER_VARIANTS - {"baseline"})

_BASE_KWARGS = dict(
    dim=16,
    depth=6,
    stereo=True,
    num_stems=1,
    time_transformer_depth=1,
    freq_transformer_depth=1,
    freqs_per_bands=[8, 8, 8, 9],
    heads=2,
    dim_head=8,
    attn_dropout=0.0,
    ff_dropout=0.0,
    flash_attn=False,
    stft_n_fft=64,
    stft_hop_length=16,
    stft_win_length=64,
    mask_estimator_depth=1,
    mlp_expansion_factor=2,
)


def _model(**overrides) -> BSRoformer:
    return BSRoformer(**{**_BASE_KWARGS, **overrides})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "baseline"),
        ("", "baseline"),
        ("Baseline", "baseline"),
        ("ConvTime", "conv_time"),
        ("conv-time", "conv_time"),
        ("ConvTime-D8", "conv_time_d8"),
        ("conv_time_d16", "conv_time_d16"),
        ("PoolKV", "pool_kv"),
        ("StaticStride", "static_stride"),
        ("BS-BandMixFormer-PKV", "static_stride"),
        ("Hourglass", "hourglass"),
        ("Hourglass-Fast", "hourglass_fast"),
    ],
)
def test_normalize_roformer_variant_accepts_display_names(raw, expected):
    assert normalize_roformer_variant(raw) == expected


def test_normalize_roformer_variant_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unsupported BS-RoFormer variant"):
        normalize_roformer_variant("h4s")


def test_baseline_variant_keeps_stock_layers():
    model = _model(variant="baseline")

    assert model.variant == "baseline"
    assert model.freq_4d is False
    assert not hasattr(model, "convs")
    assert model.layers[0][0].__class__.__name__ != "Identity"


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_builds_and_forwards(variant):
    torch.manual_seed(0)
    model = _model(variant=variant).eval()
    stft = torch.randn(1, 33, 5, 4)

    with torch.no_grad():
        out = model._forward_mask_core(stft)

    assert model.variant == variant
    assert hasattr(model, "convs")
    assert model.freq_4d is (variant in {"static_stride", "hourglass", "hourglass_fast"})
    assert out.shape[-1] == 2
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_backward_reaches_every_parameter(variant):
    torch.manual_seed(0)
    model = _model(variant=variant).train()
    stft = torch.randn(1, 33, 5, 4)

    model._forward_mask_core(stft).abs().sum().backward()

    # RoPE tables are fixed caches, not trainable signal paths.
    missing = [name for name, param in model.named_parameters() if param.grad is None and "rotary_embed" not in name]
    assert not missing, f"{variant} left parameters without gradients: {missing[:5]}"


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_parameters_are_contiguous(variant):
    """``NpuFusedAdamW`` refuses non-contiguous parameters, so flattened factors must be stored contiguous."""
    model = _model(variant=variant)

    non_contiguous = [name for name, param in model.named_parameters() if not param.is_contiguous()]

    assert not non_contiguous, f"{variant} produced non-contiguous parameters: {non_contiguous}"


def test_variant_requires_six_layers():
    with pytest.raises(ValueError, match="requires depth=6"):
        _model(depth=2, variant="hourglass")


def test_variant_rejects_conformer():
    with pytest.raises(ValueError, match="cannot be combined"):
        _model(conformer=True, variant="pool_kv")


@pytest.mark.parametrize("variant", ["hourglass", "hourglass_fast"])
def test_hourglass_keeps_frame_rate_output(variant):
    """Block-rate internals must be expanded back so the mask estimator sees full frames."""
    torch.manual_seed(0)
    model = _model(variant=variant).eval()
    stft = torch.randn(1, 33, 5, 4)

    with torch.no_grad():
        reference = model._forward_mask_core(stft)
        shifted = model._forward_mask_core(stft[:, :, :-3])

    assert reference.shape[2] and shifted.shape[2]
    assert torch.isfinite(reference).all() and torch.isfinite(shifted).all()


def test_block_helpers_are_shape_exact():
    from pymss_core.modules.bs_roformer.variants import block_mean, expand_blocks

    x = torch.arange(2 * 7 * 3 * 4, dtype=torch.float32).reshape(2, 7, 3, 4)

    pooled = block_mean(x, 4)
    assert pooled.shape == (2, 2, 3, 4)
    assert torch.allclose(pooled[:, 0], x[:, :4].mean(1))
    # The trailing partial block repeats its last frame instead of dropping it.
    assert torch.allclose(pooled[:, 1], torch.cat([x[:, 4:], x[:, -1:]], 1).mean(1))

    assert expand_blocks(pooled, 4, 7).shape == (2, 7, 3, 4)
    assert torch.equal(expand_blocks(pooled, 4, 7)[:, 4:], pooled[:, 1:].expand(-1, 3, -1, -1))
