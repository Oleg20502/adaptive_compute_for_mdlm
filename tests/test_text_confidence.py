from types import SimpleNamespace

import pytest
import torch

from adaptive_text.confidence import sample


class FixedDenoiser(torch.nn.Module):
    mask_index = 5

    def __init__(self, probabilities):
        super().__init__()
        self.register_buffer('probabilities', probabilities)
        self.states = []
        self.eval()

    def forward(self, xt, sigma):
        self.states.append(xt.clone())
        return self.probabilities.log().expand(len(xt), -1, -1).clone()


def uniform_model(length):
    probabilities = torch.zeros(length, 6)
    probabilities[:, 1:3] = .5
    return FixedDenoiser(probabilities)


def test_token_and_position_ties_variable_prefixes_exact_quotas():
    model = uniform_model(8)
    prefixes = torch.tensor([[0, 2, 0, 0], [0, 1, 2, 0]])
    lengths = torch.tensor([3, 4])
    output, meta = sample(model, prefixes, lengths, 8, 2)
    assert meta == {'nfe': 2} and len(model.states) == 2
    # Both token1 and2 have probability.5. Lowest token ID wins;
    # positions tie too: first row reveals3 earliest positions, second2.
    assert model.states[1][0].tolist() == [0, 2, 0, 1, 1, 1, 5, 5]
    assert model.states[1][1].tolist() == [0, 1, 2, 0, 1, 1, 5, 5]
    assert output[0].tolist() == [0, 2, 0, 1, 1, 1, 1, 1]
    assert output[1].tolist() == [0, 1, 2, 0, 1, 1, 1, 1]


def test_confidence_is_argmax_probability_not_raw_position_order():
    p = torch.zeros(5, 6)
    for position, token, confidence in [(0, 1, .5), (1, 2, .6), (2, 3, .9), (3, 4, .8), (4, 1, .9)]:
        p[position, token] = confidence
        p[position, 0] = 1-confidence
    model = FixedDenoiser(p)
    out, _ = sample(model, torch.tensor([[0]]), torch.tensor([1]), 5, 2)
    assert model.states[1].tolist() == [[0, 5, 3, 5, 1]]
    assert out.tolist() == [[0, 2, 3, 4, 1]]


def test_K_equals_suffix_seed_independence_no_rng_and_no_mask_proposal():
    model = uniform_model(6)
    model.probabilities[:, 5] = .9  # even hostile output can never propose MASK
    prefix, lengths = torch.tensor([[0]]), torch.tensor([1])
    torch.manual_seed(10)
    before = torch.random.get_rng_state().clone()
    first, _ = sample(model, prefix, lengths, 6, 5)
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.manual_seed(999)
    second, _ = sample(model, prefix, lengths, 6, 5)
    assert torch.equal(first, second) and not torch.any(first == 5)
    assert [(s == 5).sum().item() for s in model.states[:5]] == [5, 4, 3, 2, 1]


def test_reject_empty_steps_invalid_prefix_training_and_invalid_probabilities():
    model = uniform_model(5)
    with pytest.raises(ValueError, match='exceeds masked suffix'):
        sample(model, torch.tensor([[0, 1]]), torch.tensor([2]), 5, 4)
    assert not model.states
    with pytest.raises(ValueError, match='contains MASK'):
        sample(model, torch.tensor([[5]]), torch.tensor([1]), 5, 2)
    model.train()
    with pytest.raises(ValueError, match='eval mode'):
        sample(model, torch.tensor([[0]]), torch.tensor([1]), 5, 2)
    model.eval();model.probabilities[:] = 0
    with pytest.raises(RuntimeError, match='Nonfinite'):
        sample(model, torch.tensor([[0]]), torch.tensor([1]), 5, 2)


def test_real_backend_hook_counts_confidence_forwards_on_cpu():
    from adaptive_text.backends import SFLMBackend
    from test_text_backend import CPUTorch
    model = uniform_model(32)
    class ThroughBackbone:
        mask_index = 5
        training = False
        def __init__(self):
            self.backbone = model
        def forward(self, xt, sigma):
            return self.backbone(xt=xt, sigma=sigma)
    backend = SFLMBackend.__new__(SFLMBackend)
    backend.torch, backend.model = CPUTorch(), ThroughBackbone()
    class PrefixTokenizer:
        bos_token_id = 0
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[2]*len(text))
        def decode(self, ids, **kwargs):
            return str(ids)
    backend.tokenizer = PrefixTokenizer()
    backend.cfg = SimpleNamespace(sampler=SimpleNamespace(steps=0))
    backend.settings = {'sampler': 'confidence_argmax', 'separator': '\\n', 'length': 32, 'precision': 'upstream'}
    records, metadata = backend.generate([{'question': '2+3', 'example_id': 'a'}], 4, 123)
    assert records[0]['actual_nfe'] == metadata['sampler_nfe'] == 4
    assert records[0]['prefix_preserved'] and not records[0]['contains_mask']
    assert not model._forward_pre_hooks
