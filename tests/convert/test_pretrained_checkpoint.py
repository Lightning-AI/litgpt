# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import os

import pytest
import torch

from litgpt.scripts.convert_pretrained_checkpoint import convert_pretrained_checkpoint


def test_convert_pretrained_checkpoint(tmp_path, fake_checkpoint_dir):
    # Pretend we made a checkpoint from pretraining
    pretrained_checkpoint = {
        "model": {"some.module.weight": torch.rand(2, 2), "_orig_mod.some.other.module.weight": torch.rand(2, 2)},
        "the_optimizer": "optimizer_state",
        "other": 1,
    }
    torch.save(pretrained_checkpoint, fake_checkpoint_dir / "lit_model.pth")

    convert_pretrained_checkpoint(checkpoint_dir=fake_checkpoint_dir, output_dir=(tmp_path / "converted"))

    assert set(os.listdir(tmp_path / "converted")) == {
        "lit_model.pth",
        "model_config.yaml",
        "tokenizer_config.json",
        "tokenizer.json",
    }
    converted_checkpoint = torch.load(tmp_path / "converted" / "lit_model.pth")
    assert list(converted_checkpoint.keys()) == ["some.module.weight", "some.other.module.weight"]


def test_convert_pretrained_checkpoint_existing_empty_output_dir(tmp_path, fake_checkpoint_dir):
    torch.save({"model": {"some.module.weight": torch.rand(2, 2)}}, fake_checkpoint_dir / "lit_model.pth")
    output_dir = tmp_path / "converted"
    output_dir.mkdir()

    convert_pretrained_checkpoint(checkpoint_dir=fake_checkpoint_dir, output_dir=output_dir)

    assert (output_dir / "lit_model.pth").is_file()


def test_convert_pretrained_checkpoint_non_empty_output_dir(tmp_path, fake_checkpoint_dir):
    torch.save({"model": {"some.module.weight": torch.rand(2, 2)}}, fake_checkpoint_dir / "lit_model.pth")
    output_dir = tmp_path / "converted"
    output_dir.mkdir()
    (output_dir / "existing.txt").write_text("keep me")

    with pytest.raises(FileExistsError, match="exists and is not empty"):
        convert_pretrained_checkpoint(checkpoint_dir=fake_checkpoint_dir, output_dir=output_dir)

    assert os.listdir(output_dir) == ["existing.txt"]
