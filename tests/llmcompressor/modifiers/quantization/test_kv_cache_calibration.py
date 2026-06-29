"""
Test that start_calibration initializes KV cache observers on attention modules
regardless of their name in the module tree.

compressed_tensors' _apply_kv_cache_scheme discovers attention modules via
is_attention_module() (name-agnostic), but QuantizationMixin.start_calibration
previously relied on resolved_targets which includes "re:.*self_attn$". This
regex fails for models that name their attention differently (e.g. "attention",
"self_attention"). The fix adds an is_attention_module() fallback pass.
"""

import torch.nn as nn
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStatus,
    apply_quantization_config,
    is_attention_module,
)
from transformers import PretrainedConfig

from llmcompressor.modifiers.quantization.quantization import QuantizationModifier


class _StubAttention(nn.Module):
    """Minimal attention module recognized by is_attention_module().

    is_attention_module checks: "attention" in class name (lowercase) and
    hasattr(k_proj) or hasattr(v_proj).
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _StubBlock(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        # Named "attention" instead of "self_attn" — does NOT match
        # the "re:.*self_attn$" regex in resolved_targets.
        self.attention = _StubAttention(dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x):
        return self.mlp(self.attention(x))


class _StubModel(nn.Module):
    def __init__(self, dim: int = 16, num_layers: int = 2):
        super().__init__()
        self.config = PretrainedConfig(
            num_attention_heads=1,
            num_key_value_heads=1,
            hidden_size=dim,
        )
        self.layers = nn.ModuleList([_StubBlock(dim) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_attention_module_not_named_self_attn_gets_calibrated():
    """Attention modules named 'attention' (not 'self_attn') must still
    get observers and hooks initialized when kv_cache_scheme is set."""
    model = _StubModel(dim=16)
    modifier = QuantizationModifier(
        targets=["Linear"],
        kv_cache_scheme=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy="tensor",
            dynamic=False,
            symmetric=True,
        ),
    )

    # Verify our stub is recognized as attention
    attn_modules = [
        (name, m) for name, m in model.named_modules() if is_attention_module(m)
    ]
    assert len(attn_modules) == 2, "Expected 2 attention modules in _StubModel"

    # Verify none of them match the self_attn regex
    for name, _ in attn_modules:
        assert "self_attn" not in name, f"{name} unexpectedly matches self_attn"

    # Apply quantization config (this uses is_attention_module and WILL set scheme)
    apply_quantization_config(model, modifier.resolved_config)

    # Verify schemes were applied to attention modules by _apply_kv_cache_scheme
    for _, m in attn_modules:
        assert hasattr(m, "quantization_scheme"), (
            "apply_quantization_config should set "
            "quantization_scheme on attention modules"
        )

    # Now run start_calibration — this is what we're testing
    modifier.start_calibration(model)

    # Verify attention modules got calibration status
    for name, m in attn_modules:
        assert m.quantization_status == QuantizationStatus.CALIBRATION, (
            f"Attention module '{name}' was not calibrated — "
            f"start_calibration missed it (status={m.quantization_status})"
        )

    # Verify hooks were registered for KV cache calibration
    assert (
        len(modifier._calibration_hooks) > 0
    ), "Expected calibration hooks to be registered"

    # Clean up
    modifier.end_calibration(model)

    for name, m in attn_modules:
        assert (
            m.quantization_status == QuantizationStatus.FROZEN
        ), f"Attention module '{name}' was not frozen after end_calibration"


class _MixerAttention(nn.Module):
    """Attention sub-module recognized by is_attention_module().

    Mirrors hybrid Mamba/attention models (e.g. Nemotron-H) whose attention
    block is assigned to ``self.mixer`` rather than ``self.self_attn``. The
    class name contains "Attention" and it has k_proj/v_proj, so
    is_attention_module() returns True even though its name (".mixer") does
    NOT match the ``re:.*(self_attn|attention)$`` KV_CACHE_TARGETS regex.
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, *args, **kwargs):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _MambaMixer(nn.Module):
    """Non-attention mixer (Mamba/MLP/MoE stand-in).

    Class name lacks "attention" and it has no k_proj/v_proj, so
    is_attention_module() returns False — it must NOT be calibrated.
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.out_proj(self.in_proj(x))


class _HybridBlock(nn.Module):
    def __init__(self, attention: bool, dim: int = 16):
        super().__init__()
        # Every block names its sub-module ``mixer`` (hybrid-model convention).
        self.mixer = _MixerAttention(dim) if attention else _MambaMixer(dim)

    def forward(self, x):
        return self.mixer(x)


class _HybridModel(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.config = PretrainedConfig(
            num_attention_heads=1,
            num_key_value_heads=1,
            hidden_size=dim,
        )
        # one attention `.mixer`, one non-attention `.mixer`
        self.layers = nn.ModuleList(
            [
                _HybridBlock(attention=True, dim=dim),
                _HybridBlock(attention=False, dim=dim),
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_attention_mixer_is_calibrated_and_mamba_mixer_is_not():
    """Hybrid models name attention ``.mixer`` (not ``.self_attn``).

    The attention ``.mixer`` must get k/v observers and k_scale/v_scale, while a
    non-attention ``.mixer`` (Mamba/MLP) must be untouched. This guards the
    is_attention_module() fallback in QuantizationMixin (the name regex misses
    ``.mixer``).
    """
    model = _HybridModel(dim=16)
    modifier = QuantizationModifier(
        targets=["Linear"],
        kv_cache_scheme=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy="tensor",
            dynamic=False,
            symmetric=True,
        ),
    )

    attn_mixer = model.layers[0].mixer
    mamba_mixer = model.layers[1].mixer

    # sanity: class-based identification is correct and name-agnostic
    assert is_attention_module(attn_mixer)
    assert not is_attention_module(mamba_mixer)
    for name, m in model.named_modules():
        if is_attention_module(m):
            assert "self_attn" not in name and not name.endswith("attention")

    # apply_quantization_config (compressed-tensors) attaches the kv-cache scheme
    # to attention modules class-based, so the attn .mixer gets a scheme + kv_cache
    # attr, and the mamba .mixer (a Linear-containing module, but not attention) is
    # only touched per its Linear children, never as a kv-cache attention module.
    apply_quantization_config(model, modifier.resolved_config)
    assert hasattr(attn_mixer, "quantization_scheme")

    n_hooks_before = len(modifier._calibration_hooks)
    modifier.start_calibration(model)

    # attention .mixer must be calibrated with k/v observers and k/v hooks
    assert attn_mixer.quantization_status == QuantizationStatus.CALIBRATION
    assert hasattr(attn_mixer, "k_observer"), "attention .mixer missing k_observer"
    assert hasattr(attn_mixer, "v_observer"), "attention .mixer missing v_observer"
    # key + value calibration hooks were registered (>= 2 new hooks)
    assert len(modifier._calibration_hooks) - n_hooks_before >= 2

    # non-attention .mixer must NOT get kv-cache observers
    assert not hasattr(mamba_mixer, "k_observer")
    assert not hasattr(mamba_mixer, "v_observer")
    assert getattr(mamba_mixer, "quantization_status", None) != (
        QuantizationStatus.CALIBRATION
    )

    modifier.end_calibration(model)
    assert attn_mixer.quantization_status == QuantizationStatus.FROZEN
