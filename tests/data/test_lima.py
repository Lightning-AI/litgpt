# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

from unittest.mock import patch

import pytest
from datasets import Dataset

from litgpt.data import LIMA


@pytest.mark.parametrize("multiturn", [False, True])
def test_lima_holds_out_whole_conversations(multiturn):
    conversations = [
        [f"{name}/first", "first answer", f"{name}/follow-up", "second answer"] for name in ("A", "B", "C", "D")
    ]
    dataset = Dataset.from_dict({"conversations": conversations})
    module = LIMA(access_token="unused", include_multiturn_conversations=multiturn, val_split_fraction=0.5, seed=42)
    with patch("datasets.load_dataset", return_value={"train": dataset}):
        module.setup()

    seen = set()
    for loader in (module.train_dataloader(), module.val_dataloader()):
        pairs = [(row["instruction"], row["output"]) for row in loader.dataset.data]
        names = {question.split("/")[0] for question, _ in pairs}
        assert len(names) == 2
        assert names.isdisjoint(seen)
        seen.update(names)
        expected = [(f"{name}/first", "first answer") for name in names]
        if multiturn:
            expected.extend((f"{name}/follow-up", "second answer") for name in names)
        assert sorted(pairs) == sorted(expected)
    assert seen == {"A", "B", "C", "D"}
