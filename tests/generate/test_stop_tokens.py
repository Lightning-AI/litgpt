# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

from unittest import mock

import pytest
import torch

from litgpt.generate.base import batched_generate_fn, generate_fn


class _DummyModel:
    max_seq_length = 64

    def modules(self):
        return []


@pytest.mark.parametrize(
    ("generated", "stop_tokens", "include_eos", "expected"),
    [
        # Overlapping repeated prefix: [1, 1, 2] contains stop sequence [1, 2]
        ([1, 1, 2, 9], ([1, 2],), False, [1]),
        ([1, 1, 2, 9], ([1, 2],), True, [1, 1, 2]),
        # Multi-step KMP prefix fallback: [1, 2, 1, 2, 1, 3] contains [1, 2, 1, 3]
        ([1, 2, 1, 2, 1, 3, 9], ([1, 2, 1, 3],), False, [1, 2]),
        ([1, 2, 1, 2, 1, 3, 9], ([1, 2, 1, 3],), True, [1, 2, 1, 2, 1, 3]),
        # Longer partially-matching stop sequence holds back token 9 before shorter [1, 2] completes
        ([9, 1, 2, 8], ([9, 1, 3], [1, 2]), False, [9]),
        ([9, 1, 2, 8], ([9, 1, 3], [1, 2]), True, [9, 1, 2]),
        # Single-token stop sequence baseline
        ([5, 6, 7, 8], ([7],), False, [5, 6]),
        ([5, 6, 7, 8], ([7],), True, [5, 6, 7]),
    ],
)
def test_generate_fn_stop_tokens(generated, stop_tokens, include_eos, expected):
    prompt = torch.tensor([0], dtype=torch.int64)
    token_iter = iter(torch.tensor([t], dtype=torch.int64) for t in generated)

    with mock.patch("litgpt.generate.base.next_token", side_effect=lambda *args, **kwargs: next(token_iter)):
        out = list(
            generate_fn(
                _DummyModel(),
                prompt=prompt,
                max_returned_tokens=len(prompt) + len(generated),
                stop_tokens=stop_tokens,
                include_prompt=False,
                include_eos=include_eos,
            )
        )

    assert [t.item() for t in out] == expected


def test_batched_generate_fn_overlapping_and_multi_token_stop_sequences():
    prompts = torch.tensor([[0], [0]], dtype=torch.int64)
    # Batch item 0: [7, 1, 1, 2, 9, 9] -> stops before [1, 2], yielding [7, 1]
    # Batch item 1: [4, 5, 4, 5, 4, 6] -> stops before [4, 5, 4, 6], yielding [4, 5]
    steps = [
        torch.tensor([[7], [4]], dtype=torch.int64),
        torch.tensor([[1], [5]], dtype=torch.int64),
        torch.tensor([[1], [4]], dtype=torch.int64),
        torch.tensor([[2], [5]], dtype=torch.int64),
        torch.tensor([[9], [4]], dtype=torch.int64),
        torch.tensor([[9], [6]], dtype=torch.int64),
    ]
    step_iter = iter(steps)

    with mock.patch("litgpt.generate.base.batched_next_token", side_effect=lambda *args, **kwargs: next(step_iter)):
        yielded = list(
            batched_generate_fn(
                _DummyModel(),
                prompts=prompts,
                max_returned_tokens=1 + len(steps),
                sample_args={},
                stop_tokens=([1, 2], [4, 5, 4, 6]),
                include_prompt=False,
                include_eos=False,
            )
        )

    stream0 = [row[0].item() for row in yielded if row[0] is not None]
    stream1 = [row[1].item() for row in yielded if row[1] is not None]
    assert stream0 == [7, 1]
    assert stream1 == [4, 5]
