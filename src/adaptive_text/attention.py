"""Narrow, inference-only S-FLM compatibility layer; no installed files patched.

RoPE uses the split-half convention of flash_attn.layers.rotary. SDPA is the
default. Optional FA3 changes only the attention kernel, never the mask/RoPE.
"""

import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from types import ModuleType

import torch
from torch.nn import functional as F

from .io import file_hash


def rotary(x, cos, sin, interleaved=False):
    if interleaved:
        raise ValueError("Only upstream MDLM split-half RoPE is supported")
    dim = 2 * cos.shape[-1]
    if cos.shape != sin.shape or dim > x.shape[-1] or cos.shape[-2] != x.shape[1]:
        raise ValueError("Incompatible RoPE dimensions")
    # The upstream packed Triton RoPE kernel uses fp32 intermediates for half
    # inputs. Preserve that convention, then round back to the input dtype.
    work = x[..., :dim].float() if x.dtype in {torch.float16, torch.bfloat16} else x[..., :dim]
    a, b = work.chunk(2, dim=-1)
    rotated = torch.cat((-b, a), dim=-1)
    c = torch.cat((cos, cos), dim=-1).unsqueeze(-2).to(work.dtype)
    s = torch.cat((sin, sin), dim=-1).unsqueeze(-2).to(work.dtype)
    return torch.cat(((work * c + rotated * s).to(x.dtype), x[..., dim:]), dim=-1)


def rotary_qkv(qkv, cos, sin, cos_k=None, sin_k=None, interleaved=False,
               seqlen_offsets=0, **kwargs):
    if kwargs or seqlen_offsets != 0 or qkv.ndim != 5 or qkv.shape[2] != 3:
        raise ValueError("Only full-sequence packed QKV RoPE is supported")
    qkv[:, :, 0].copy_(rotary(qkv[:, :, 0], cos, sin, interleaved))
    qkv[:, :, 1].copy_(rotary(qkv[:, :, 1], cos if cos_k is None else cos_k,
                            sin if sin_k is None else sin_k, interleaved))
    return qkv


def install(mode="sdpa", fa3_path=None):
    if "flash_attn" in sys.modules:
        raise RuntimeError("Install attention adapter before any flash_attn/S-FLM imports")
    if mode not in {"sdpa", "fa3"}:
        raise ValueError("Unknown attention adapter")
    metadata = {"mode": mode, "rope": "torch-split-half", "source_sha256": file_hash(__file__)}
    fa3 = None
    if mode == "fa3":
        if not fa3_path:
            raise ValueError("FA3 requires backend.fa3_path (build directory)")
        root = Path(fa3_path).resolve()
        if not (root / "vllm_flash_attn3").is_dir():
            raise ValueError("fa3_path must contain vllm_flash_attn3/")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        fa3 = importlib.import_module("vllm_flash_attn3")
        metadata["build_hashes"] = {p.name: file_hash(p) for p in root.iterdir()
                                    if p.suffix in {".py", ".so", ".json"}}

    def attention(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                  window_size=(-1, -1), softcap=0.0, **kwargs):
        if dropout_p != 0 or window_size != (-1, -1) or kwargs:
            raise ValueError("Unsupported attention option; no silent semantic fallback")
        if fa3 is not None:
            result = fa3.flash_attn_func(q, k, v, softmax_scale=softmax_scale,
                                        causal=causal, softcap=softcap)
            return result[0] if isinstance(result, tuple) else result
        if softcap != 0:
            raise ValueError("Softcap is unsupported by the SDPA compatibility layer")
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=0.0, is_causal=causal, scale=softmax_scale).transpose(1, 2)

    def packed(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        return attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], dropout_p,
                         softmax_scale, causal, **kwargs)

    modules = {}
    for name in ["flash_attn", "flash_attn.layers", "flash_attn.layers.rotary"]:
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        module.__path__ = []
        modules[name] = module
    modules["flash_attn"].__version__ = "0.0.0"
    modules["flash_attn"].flash_attn_func = attention
    modules["flash_attn"].flash_attn_qkvpacked_func = packed
    modules["flash_attn"].layers = modules["flash_attn.layers"]
    modules["flash_attn.layers"].rotary = modules["flash_attn.layers.rotary"]
    modules["flash_attn.layers.rotary"].apply_rotary_emb_torch = rotary
    modules["flash_attn.layers.rotary"].apply_rotary_emb_qkv_ = rotary_qkv
    sys.modules.update(modules)
    return metadata


def configure_model(mode):
    """Called after S-FLM imports. The MDLM full-attention path bypasses FA2's
    public API, so explicitly wire it to FA3 only when requested."""
    if mode == "sdpa":
        return
    dit = importlib.import_module("models.dit")
    attention = sys.modules["flash_attn"].flash_attn_func

    def full(q, k, v):
        return attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                         causal=False).transpose(1, 2)

    dit._sdpa_full = full
