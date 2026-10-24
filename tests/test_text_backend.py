"""Exercise the real adapter's prefix/NFE contract on CPU with a fake model."""

from types import SimpleNamespace

import pytest
import torch

from adaptive_text.backends import SFLMBackend


class CPUTorch:
    """Only map CUDA placement/synchronization; run real tensors and hooks."""
    def __init__(self):
        self.cuda = SimpleNamespace(manual_seed_all=lambda x: None,
                                    reset_peak_memory_stats=lambda: None,
                                    synchronize=lambda: None,
                                    max_memory_allocated=lambda: 0)

    def __getattr__(self, key):
        return getattr(torch, key)

    def tensor(self, value, **kwargs):
        kwargs.pop("device", None)
        return torch.tensor(value, **kwargs)

    def zeros(self, shape, **kwargs):
        kwargs.pop("device", None)
        return torch.zeros(shape, **kwargs)


class Tokenizer:
    bos_token_id = 1
    mask_token_id = 99

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[ord(c) % 30 + 2 for c in text])

    def decode(self, ids, **kwargs):
        return str(ids)


class Backbone(torch.nn.Module):
    def forward(self, xt):
        return xt


class FakeModel:
    def __init__(self):
        self.backbone = Backbone()
        self.modify_prefix = False
        self.metadata_offset = 0
        self.variable_batch = False

    def generate_samples(self, num_samples, num_steps, prefix_tokens, prefix_lengths):
        result = torch.full((num_samples, 32), 7, dtype=torch.long)
        for i, length in enumerate(prefix_lengths):
            result[i, :length] = prefix_tokens[i, :length]
        for _ in range(num_steps):
            self.backbone(result[:1] if self.variable_batch else result)
        if self.modify_prefix:
            result[0, 0] = 88
        return result, {"nfe": num_steps + self.metadata_offset}


@pytest.fixture
def backend():
    instance = SFLMBackend.__new__(SFLMBackend)
    instance.torch = CPUTorch()
    instance.tokenizer = Tokenizer()
    instance.model = FakeModel()
    instance.cfg = SimpleNamespace(sampler=SimpleNamespace(steps=0))
    instance.settings = {"separator": "\\n", "length": 32, "precision": "upstream"}
    return instance


def test_variable_prefixes_and_measured_backbone_nfe(backend):
    samples, timing = backend.generate([
        {"example_id": "a", "question": "1+2"},
        {"example_id": "b", "question": "1+2+3"}], 4, 123)
    assert [s["prompt_length"] for s in samples] == [6, 8]
    assert all(s["actual_nfe"] == 4 and s["prefix_preserved"] for s in samples)
    assert samples[0]["generated_token_ids"] == [7] * 26
    assert samples[1]["generated_token_ids"] == [7] * 24
    assert timing["sampler_nfe"] == 4


@pytest.mark.parametrize("flag,error", [
    ("modify_prefix", "prefix"), ("metadata_offset", "NFE mismatch"),
    ("variable_batch", "Variable-size")])
def test_adapter_rejects_protocol_violations(backend, flag, error):
    setattr(backend.model, flag, True)
    with pytest.raises(RuntimeError, match=error):
        backend.generate([{"example_id": "a", "question": "1+2"},
                          {"example_id": "b", "question": "1+2+3"}], 4, 123)
    assert len(backend.model.backbone._forward_pre_hooks) == 0


def test_overlong_prompt_is_not_silently_truncated(backend):
    with pytest.raises(ValueError, match="no silent truncation"):
        backend.generate([{"example_id": "a", "question": "x" * 40}], 4, 123)
