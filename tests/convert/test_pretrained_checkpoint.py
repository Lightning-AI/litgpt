# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import os
import re
import zipfile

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


def test_convert_pretrained_checkpoint_no_duplicate_storage(tmp_path, fake_checkpoint_dir):
    weight = torch.rand(4, 8)
    model = {"weight": weight, "transposed": weight.T, "other": torch.rand(4, 8)}
    torch.save({"model": model}, fake_checkpoint_dir / "lit_model.pth")

    convert_pretrained_checkpoint(checkpoint_dir=fake_checkpoint_dir, output_dir=tmp_path / "converted")

    output = tmp_path / "converted" / "lit_model.pth"
    with zipfile.ZipFile(output) as archive:
        records = [name for name in archive.namelist() if re.search(r"/data/\d+$", name)]
    assert len(records) == 2

    result = torch.load(output)
    for key, tensor in model.items():
        torch.testing.assert_close(result[key], tensor, rtol=0, atol=0, check_stride=True)
    assert result["weight"].untyped_storage().data_ptr() == result["transposed"].untyped_storage().data_ptr()
