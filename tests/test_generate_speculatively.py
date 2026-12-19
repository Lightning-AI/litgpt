# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import re
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import ANY, Mock, call

import pytest
import torch
import yaml
from torch import nn

import litgpt.generate.speculative_decoding as generate
from litgpt import GPT, Config
from litgpt.utils import _RunIf


def test_speculative_decoding_target_never_accepts_draft_tokens():
    class DraftModel(nn.Module):
        def forward(self, **kwargs):
            return torch.tensor([1, 2, 3, 4, 5, 0, 0, 0, 0, 0], dtype=torch.float)[None, None, ...]  # (B, T, C)

    class TargetModel(nn.Module):
        def forward(self, idx, **kwargs):
            _, T = idx.shape
            return torch.tensor([[0, 0, 0, 0, 0, 6, 7, 8, 9, 10]] * T, dtype=torch.float)[None, ...]  # (B, T, C)

    draft_model = DraftModel()
    target_model = TargetModel()

    token = torch.tensor([-1])
    input_pos = torch.tensor([0])
    sample_kwargs = dict(top_k=None, top_p=0.0, temperature=0.0)  # to make sampling consistent
    output = generate.speculative_decoding(
        draft_model, target_model, token, input_pos, input_pos, speculative_k=3, **sample_kwargs
    )

    # target model never accepts draft model's output, thus the output of the `speculative_decoding`
    # is a single token sampled from the target model
    assert len(output) == 1
    assert output > 5


def test_speculative_decoding_target_always_accepts_draft_tokens():
    class DraftModel(nn.Module):
        def forward(self, **kwargs):
            return torch.tensor([0, 0, 3, 4, 5, 6, 7, 8, 0, 0], dtype=torch.float)[None, None, ...]  # (B, T, C)

    class TargetModel(nn.Module):
        def forward(self, idx, **kwargs):
            _, T = idx.shape
            return torch.tensor([[0, 0, 3, 4, 5, 6, 7, 8, 0, 0]] * T, dtype=torch.float)[None, ...]  # (B, T, C)

    draft_model = DraftModel()
    target_model = TargetModel()

    token = torch.tensor([-1])
    input_pos = torch.tensor([0])
    sample_kwargs = dict(top_k=None, top_p=0.0, temperature=0.0)  # to make sampling consistent
    output = generate.speculative_decoding(
        draft_model, target_model, token, input_pos, input_pos, speculative_k=3, **sample_kwargs
    )

    # target model always accepts draft model's output, thus the output of the `speculative_decoding`
    # is 4 tokens (3 accepted draft tokens + 1 sampled from target model's output)
    assert len(output) == 4
    assert torch.all((output >= 3) & (output <= 8))


def test_speculative_decoding_target_sometimes_accepts_draft_tokens():
    class DraftModel(nn.Module):
        def forward(self, **kwargs):
            return torch.tensor([0, 0, 3, 4, 10, 9, 7, 8, 0, 0], dtype=torch.float)[None, None, ...]  # (B, T, C)

    class TargetModel(nn.Module):
        def forward(self, idx, **kwargs):
            return torch.tensor(
                [
                    [0, 0, 0, 0, 10, 9, 0, 0, 0, 0],
                    [0, 0, 0, 0, 10, 9, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 10],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 10],
                ],
                dtype=torch.float,
            )[None, ...]  # (B, T, C)

    draft_model = DraftModel()
    target_model = TargetModel()

    token = torch.tensor([-1])
    input_pos = torch.tensor([0])
    sample_kwargs = dict(top_k=None, top_p=0.0, temperature=0.0)  # to make sampling consistent
    output = generate.speculative_decoding(
        draft_model, target_model, token, input_pos, input_pos, speculative_k=3, **sample_kwargs
    )

    # target model accepts only 2 out of 3 draft model's output, thus the output of the `speculative_decoding`
    # is 3 tokens (2 accepted draft tokens + 1 sampled from adjusted distribution)
    assert len(output) == 3
    assert torch.equal(output, torch.tensor([4, 4, 9]))


@pytest.mark.parametrize("max_seq_length", (10, 15, 20, 25))
@pytest.mark.parametrize("speculative_k", (1, 2, 3))
def test_generate(max_seq_length, speculative_k):
    # create a prompt
    T = 5
    input_idx = torch.arange(0, T)
    max_new_tokens = max_seq_length - T

    # prepare models
    draft_model = GPT(Config(vocab_size=16, block_size=64, n_layer=1, n_head=4, n_embd=8))
    target_model = GPT(Config(vocab_size=16, block_size=128, n_layer=2, n_head=8, n_embd=16))
    for model in (draft_model, target_model):
        model.max_seq_length = max_seq_length
        model.set_kv_cache(batch_size=1)

    # generate tokens
    out, acceptance_rate = generate.generate(
        draft_model, target_model, input_idx, T + max_new_tokens, top_k=1, speculative_k=speculative_k
    )

    # validate
    assert out.size(0) == T + max_new_tokens - 1, (out.size(0), T + max_new_tokens - 1)
    assert 0.0 <= acceptance_rate <= 1.0


@_RunIf(min_cuda_gpus=1)  # speculative decoding makes sense only on a GPU
def test_main(fake_checkpoint_dir, monkeypatch, tensor_like):
    # prepare configs for draft and target models
    draft_model_dir = fake_checkpoint_dir / "draft_model"
    draft_model_dir.mkdir()
    target_model_dir = fake_checkpoint_dir / "target_model"
    target_model_dir.mkdir()

    draft_model_config = dict(vocab_size=16, block_size=64, n_layer=1, n_head=4, n_embd=8)
    target_model_config = dict(vocab_size=16, block_size=128, n_layer=2, n_head=8, n_embd=16)

    (draft_model_dir / "model_config.yaml").write_text(yaml.dump(draft_model_config))
    (target_model_dir / "model_config.yaml").write_text(yaml.dump(target_model_config))

    # create empty files required for validation
    for model_dir in (draft_model_dir, target_model_dir):
        (model_dir / "tokenizer.json").touch()
        (model_dir / "tokenizer_config.json").touch()
        (model_dir / "lit_model.pth").touch()

    # moke functions
    module_mock = Mock()
    module_mock.config.block_size = 128
    load_mock = Mock()
    load_mock.return_value = load_mock
    monkeypatch.setattr(generate, "load_checkpoint", load_mock)
    tokenizer_mock = Mock()
    tokenizer_mock.return_value.encode.return_value = torch.tensor([1, 2, 3])
    tokenizer_mock.return_value.decode.return_value = "foo bar baz"
    monkeypatch.setattr(generate, "Tokenizer", tokenizer_mock)
    generate_mock = Mock()
    generated_tokens = torch.tensor([3, 2, 1])
    acceptance_rate = 0.0
    generate_mock.return_value = (generated_tokens, acceptance_rate)
    monkeypatch.setattr(generate, "generate", generate_mock)

    # do the sampling
    num_samples = 2
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        generate.main(
            draft_model_checkpoint_dir=draft_model_dir,
            target_model_checkpoint_dir=target_model_dir,
            temperature=2.0,
            top_k=2,
            top_p=0.9,
            num_samples=num_samples,
        )

    assert len(tokenizer_mock.return_value.decode.mock_calls) == num_samples
    assert torch.allclose(tokenizer_mock.return_value.decode.call_args[0][0], generate_mock.return_value[0])
    assert (
        generate_mock.mock_calls
        == [
            call(
                ANY,
                ANY,
                tensor_like,
                53,
                temperature=2.0,
                top_k=2,
                top_p=0.9,
                stop_tokens=[tokenizer_mock.return_value.eos_id],
                speculative_k=3,
            )
        ]
        * num_samples
    )
    expected_output = "foo bar baz\nAcceptance rate: 0.00%\n" * num_samples
    # Allow for the config to be printed before the expected repeated strings.
    pattern = rf".*^{re.escape(expected_output.strip())}$.*"
    assert re.match(pattern, out.getvalue().strip(), re.DOTALL | re.MULTILINE)

    err_value = err.getvalue()
    expected_parts = [
        "'padded_vocab_size': 512",
        "'n_layer': 2",
        "'n_head': 4",
    ]
    assert all(part in err_value for part in expected_parts)


def test_cli():
    args = ["litgpt", "generate_speculatively", "-h"]
    output = subprocess.check_output(args)
    output = str(output.decode())
    assert "Default generation option" in output


@pytest.mark.parametrize(
    "sample_kwargs",
    [
        dict(temperature=1.0, top_p=0.9, top_k=None),
        dict(temperature=0.8, top_p=0.9, top_k=4),
        dict(temperature=0.5, top_p=0.5, top_k=5),
    ],
)
def test_speculative_decoding_rejection_with_top_p(sample_kwargs):
    # Rejecting a draft token with top_p < 1.0 previously passed the already-normalized
    # adjusted_distribution back through sample(..., apply_softmax=False, top_p=...),
    # which called sample_top_p and filled masked probabilities with -inf, crashing torch.multinomial.
    class DraftModel(nn.Module):
        def forward(self, **kwargs):
            logits = [10.0] + [0.0] * 15
            return torch.tensor(logits, dtype=torch.float)[None, None, ...]

    class TargetModel(nn.Module):
        def forward(self, idx, **kwargs):
            _, T = idx.shape
            row = [0.0] * 13 + [6.0, 5.0, 4.0]
            return torch.tensor([row] * T, dtype=torch.float)[None, ...]

    torch.manual_seed(0)
    output = generate.speculative_decoding(
        DraftModel(),
        TargetModel(),
        token=torch.tensor([0]),
        input_pos=torch.tensor([0]),
        input_pos_maxp1=1,
        speculative_k=3,
        **sample_kwargs,
    )
    assert len(output) == 1
    assert output.item() in (13, 14, 15)


def test_speculative_decoding_rejection_does_not_reapply_filters(monkeypatch):
    # Leviathan et al. (2023) requires sampling directly from p'(x) = norm(max(0, p_target(x) - p_draft(x))).
    # Re-applying top_k/top_p/temperature to adjusted_distribution distorts the distribution (e.g. top_p < 1
    # would drop valid tokens in p' or crash, and top_k would re-truncate if top_k were smaller).
    class DraftModel(nn.Module):
        def forward(self, **kwargs):
            # Puts nearly all mass on token 0
            return torch.tensor([20.0, -20.0, -20.0, -20.0], dtype=torch.float)[None, None, ...]

    class TargetModel(nn.Module):
        def forward(self, idx, **kwargs):
            _, T = idx.shape
            # Equal probability mass across tokens 1, 2, 3 (all three kept under top_p=0.95)
            return torch.tensor([[-20.0, 0.0, 0.0, 0.0]] * T, dtype=torch.float)[None, ...]

    observed_probs = []
    orig_multinomial = generate.multinomial_num_samples_1

    def spy_multinomial(probs):
        observed_probs.append(probs.clone())
        return orig_multinomial(probs)

    monkeypatch.setattr(generate, "multinomial_num_samples_1", spy_multinomial)

    torch.manual_seed(0)
    output = generate.speculative_decoding(
        DraftModel(),
        TargetModel(),
        token=torch.tensor([0]),
        input_pos=torch.tensor([0]),
        input_pos_maxp1=1,
        speculative_k=1,
        temperature=0.5,
        top_k=3,
        top_p=0.95,
    )
    assert len(output) == 1
    assert output.item() in (1, 2, 3)
    # Last multinomial call is the rejection resample; probabilities must be exact uniform [0, 1/3, 1/3, 1/3].
    resample_probs = observed_probs[-1]
    assert torch.allclose(resample_probs, torch.tensor([0.0, 1 / 3, 1 / 3, 1 / 3]), atol=1e-5)


def test_sample_apply_softmax_false_with_top_p():
    probs = torch.tensor([[[0.55, 0.30, 0.10, 0.05]]], dtype=torch.float)
    torch.manual_seed(0)
    token, filtered_probs = generate.sample(probs, temperature=0.8, top_p=0.6, apply_softmax=False)
    assert token.shape == (1,)
    assert torch.isfinite(filtered_probs).all()
    assert (filtered_probs >= 0).all()
    assert torch.isclose(filtered_probs.sum(), torch.tensor(1.0), atol=1e-6)
    # Token 0 (0.55) + token 1 (0.30) form the minimal nucleus exceeding 0.6; tokens 2 and 3 must be zeroed.
    assert filtered_probs[2] == 0.0
    assert filtered_probs[3] == 0.0
    assert token.item() in (0, 1)
