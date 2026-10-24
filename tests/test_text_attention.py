import importlib
import sys
from types import ModuleType

import pytest
import torch

from adaptive_text.attention import install, rotary, rotary_qkv


def test_rope_matches_complex_rotation_and_preserves_v():
    torch.manual_seed(123)
    x = torch.randn(2, 7, 3, 4, 8, dtype=torch.float64)
    angles = torch.randn(7, 4, dtype=torch.float64)
    cos, sin = angles.cos(), angles.sin()
    expected = []
    for component in [0, 1]:
        a, b = x[:, :, component].chunk(2, dim=-1)
        z = torch.complex(a, b) * torch.exp(1j * angles[:, None, :])
        expected.append(torch.cat((z.real, z.imag), dim=-1))
    actual = rotary_qkv(x.clone(), cos, sin)
    assert torch.allclose(actual[:, :, 0], expected[0], atol=1e-12)
    assert torch.allclose(actual[:, :, 1], expected[1], atol=1e-12)
    assert torch.equal(actual[:, :, 2], x[:, :, 2])


def test_partial_rope_keeps_tail():
    x = torch.randn(2, 7, 4, 8)
    c = torch.ones(7, 2)
    s = torch.zeros(7, 2)
    assert torch.equal(rotary(x, c, s), x)
    with pytest.raises(ValueError, match="split-half"):
        rotary(x, c, s, interleaved=True)


def test_bf16_rope_uses_fp32_intermediates():
    torch.manual_seed(27)
    x = torch.randn(2, 7, 4, 8).bfloat16()
    angle = torch.randn(7, 4)
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    assert torch.equal(rotary(x, cos, sin), rotary(x.float(), cos.float(), sin.float()).bfloat16())


def test_fa3_tuple_output_is_normalized(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    (tmp_path / "vllm_flash_attn3").mkdir()
    fake = ModuleType("vllm_flash_attn3")
    fake.flash_attn_func = lambda q, k, v, **kwargs: (q + v, torch.zeros(1))
    monkeypatch.setitem(sys.modules, "vllm_flash_attn3", fake)
    names = ["flash_attn", "flash_attn.layers", "flash_attn.layers.rotary"]
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        install("fa3", str(tmp_path))
        q, k, v = [torch.randn(1, 7, 3, 8) for _ in range(3)]
        assert torch.equal(sys.modules["flash_attn"].flash_attn_func(q, k, v), q + v)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


@pytest.mark.parametrize("causal", [False, True])
def test_adapter_sdpa_matches_explicit_attention(causal):
    names = ["flash_attn", "flash_attn.layers", "flash_attn.layers.rotary"]
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        install("sdpa")
        fa = importlib.import_module("flash_attn")
        torch.manual_seed(45)
        q, k, v = [torch.randn(2, 7, 3, 8, dtype=torch.float64) for _ in range(3)]
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / 8**.5
        if causal:
            scores.masked_fill_(torch.ones(7, 7, dtype=torch.bool).triu(1), -float("inf"))
        expected = (scores.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2)
        assert torch.allclose(fa.flash_attn_func(q, k, v, causal=causal), expected, atol=1e-12)
        assert torch.allclose(fa.flash_attn_qkvpacked_func(torch.stack((q, k, v), dim=2),
                                                         causal=causal), expected, atol=1e-12)
        with pytest.raises(ValueError, match="Unsupported"):
            fa.flash_attn_func(q, k, v, dropout_p=.1)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
