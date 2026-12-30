# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from litgpt import GPT, Config
from litgpt.generate import base
from litgpt.generate import speculative_decoding as spec


@pytest.mark.parametrize("new_tokens", [1, 2, 4, 7])
@pytest.mark.parametrize("speculative_k", [1, 3, 8])
@pytest.mark.parametrize("same_weights", [True, False])
@pytest.mark.parametrize("include_prompt", [True, False])
def test_generate_minimal_kv_cache(new_tokens, speculative_k, same_weights, include_prompt):
    # The final output token need not be written to the KV cache. The public
    # generate() checks explicitly allow a cache of max_returned_tokens - 1.
    torch.manual_seed(123)
    prompt = torch.tensor([1, 2, 3])
    limit = len(prompt) + new_tokens
    config = Config(vocab_size=16, padding_multiple=1, block_size=16, n_layer=1, n_head=2, n_embd=8)
    target = GPT(config).eval()
    reference = deepcopy(target)
    draft = deepcopy(target) if same_weights else GPT(config).eval()
    for model in (target, reference, draft):
        model.max_seq_length = limit - 1
        model.set_kv_cache(batch_size=1)
    expected = base.generate(reference, prompt, limit, temperature=0.0, top_k=1, include_prompt=include_prompt)
    actual, rate = spec.generate(
        draft,
        target,
        prompt,
        limit,
        temperature=0.0,
        top_k=1,
        include_prompt=include_prompt,
        speculative_k=speculative_k,
    )
    assert actual.tolist() == expected.tolist()
    assert 0 <= rate <= 1


@pytest.mark.parametrize("include_prompt", [True, False])
def test_generate_prefill_stop_does_not_decode(include_prompt):
    torch.manual_seed(8)
    prompt = torch.tensor([1, 2])
    config = Config(vocab_size=16, padding_multiple=1, block_size=16, n_layer=1, n_head=2, n_embd=8)
    target = GPT(config).eval()
    reference = deepcopy(target)
    draft = deepcopy(target)
    for model in (target, reference, draft):
        model.max_seq_length = 7
        model.set_kv_cache(batch_size=1)
    expected_first = base.generate(reference, prompt, 3, temperature=0.0, top_k=1, include_prompt=False).item()
    with patch.object(spec, "speculative_decoding", wraps=spec.speculative_decoding) as rounds:
        actual, rate = spec.generate(
            draft,
            target,
            prompt,
            8,
            temperature=0.0,
            top_k=1,
            stop_tokens=[expected_first],
            include_prompt=include_prompt,
            speculative_k=3,
        )
    assert actual.tolist() == (prompt.tolist() if include_prompt else [])
    assert actual.dtype == prompt.dtype
    assert actual.device == prompt.device
    assert rate == 0.0
    rounds.assert_not_called()


class PositionModel(torch.nn.Module):
    def __init__(self, max_seq_length):
        super().__init__()
        self.max_seq_length = max_seq_length
        self.positions = []

    def forward(self, idx, input_pos, input_pos_maxp1=None):
        self.positions.extend(input_pos.tolist())
        assert int(input_pos.max()) < self.max_seq_length
        logits = torch.zeros((*idx.shape, 16))
        logits.scatter_(-1, (input_pos + 6).view(1, -1, 1), 10.0)
        return logits


@pytest.mark.parametrize("include_prompt", [True, False])
@pytest.mark.parametrize("stop_tokens", [[], [8]])
@pytest.mark.parametrize("cache_size", [3, 4])
def test_generate_last_slot(include_prompt, stop_tokens, cache_size):
    # prefill at positions 0,1 -> token 7; final input position 2 -> token 8.
    # Even with spare cache capacity, do not run a draft round past the budget.
    draft, target = PositionModel(cache_size), PositionModel(cache_size)
    prompt = torch.tensor([1, 2])
    actual, rate = spec.generate(
        draft,
        target,
        prompt,
        4,
        temperature=0.0,
        top_k=1,
        stop_tokens=stop_tokens,
        speculative_k=3,
        include_prompt=include_prompt,
    )
    expected = ([1, 2] if include_prompt else []) + ([7] if stop_tokens else [7, 8])
    assert actual.tolist() == expected
    assert draft.positions == [0, 1]
    assert target.positions == [0, 1, 2]
    assert rate == 0.0


@pytest.mark.parametrize("speculative_k", [0, -1])
def test_generate_rejects_invalid_lookahead_even_with_one_output_slot(speculative_k):
    draft, target = PositionModel(2), PositionModel(2)
    with pytest.raises(ValueError, match="speculative_k must be >= 1"):
        spec.generate(draft, target, torch.tensor([1, 2]), 3, speculative_k=speculative_k)


@pytest.mark.parametrize("new_tokens", [2, 5, 8])
@pytest.mark.parametrize("speculative_k", [1, 5])
def test_generate_stochastic_budget(new_tokens, speculative_k):
    torch.manual_seed(456)
    prompt = torch.tensor([1, 2, 3])
    limit = len(prompt) + new_tokens
    config = Config(vocab_size=16, padding_multiple=1, block_size=16, n_layer=1, n_head=2, n_embd=8)
    draft, target = GPT(config).eval(), GPT(config).eval()
    for model in (draft, target):
        model.max_seq_length = limit - 1
        model.set_kv_cache(batch_size=1)
    actual, rate = spec.generate(
        draft,
        target,
        prompt,
        limit,
        temperature=0.8,
        top_k=3,
        top_p=1.0,
        speculative_k=speculative_k,
        include_prompt=False,
    )
    assert actual.numel() == new_tokens
    assert (0 <= actual).all() and (actual < config.vocab_size).all()
    assert 0.0 <= rate <= 1.0
