# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import os
from zipfile import ZipFile

import lightning as L
import pytest
import torch

from litgpt import GPT, Config
from litgpt.scripts.convert_pretrained_checkpoint import convert_pretrained_checkpoint
from litgpt.utils import load_checkpoint


def test_convert_pretrained_checkpoint(tmp_path, fake_checkpoint_dir):
    # Pretend we made a checkpoint from pretraining
    weight = torch.arange(6, dtype=torch.float32).view(2, 3)
    other_weight = torch.arange(9, dtype=torch.float64).view(3, 3)[1:, 1:]
    pretrained_checkpoint = {
        "model": {
            "some.module.weight": weight,
            "_orig_mod.some.other.module.weight": other_weight,
            "some.tied.module.weight": weight.T,
        },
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
    converted_path = tmp_path / "converted" / "lit_model.pth"
    converted_checkpoint = torch.load(converted_path)
    assert list(converted_checkpoint) == ["some.module.weight", "some.other.module.weight", "some.tied.module.weight"]
    for actual, expected in zip(converted_checkpoint.values(), (weight, other_weight, weight.T), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)
        assert actual.storage_offset() == expected.storage_offset()
    base, other, tied = (tensor.untyped_storage().data_ptr() for tensor in converted_checkpoint.values())
    assert base == tied
    assert base != other

    with ZipFile(converted_path) as archive:
        storage_records = [name for name in archive.namelist() if "/data/" in name]
    assert len(storage_records) == 2


def test_convert_pretrained_checkpoint_rejects_non_tensor(tmp_path, fake_checkpoint_dir):
    model = {"weight": torch.ones(2, 2), "_extra_state": {"epoch": 3}}
    torch.save({"model": model}, fake_checkpoint_dir / "lit_model.pth")

    with pytest.raises(TypeError, match="'_extra_state'.*dict"):
        convert_pretrained_checkpoint(fake_checkpoint_dir, tmp_path / "converted")


@pytest.fixture
def small_gpt():
    return GPT(Config(n_layer=1, n_embd=16, n_head=2, block_size=8, vocab_size=32, padding_multiple=1)).eval()


@pytest.mark.parametrize("kind", ["meta", "sparse_coo"])
def test_convert_pretrained_checkpoint_rejects_unsupported_tensor(tmp_path, fake_checkpoint_dir, small_gpt, kind):
    model = small_gpt.state_dict()
    weight = model["lm_head.weight"]
    model["lm_head.weight"] = torch.empty_like(weight, device="meta") if kind == "meta" else weight.to_sparse()
    torch.save({"model": model}, fake_checkpoint_dir / "lit_model.pth")

    with pytest.raises(ValueError, match=rf"'lm_head\.weight'.*{kind}"):
        convert_pretrained_checkpoint(fake_checkpoint_dir, tmp_path / "converted")
    assert not (tmp_path / "converted" / "lit_model.pth").exists()


@pytest.mark.parametrize("tied", [False, True])
def test_load_converted_pretrained_checkpoint(tmp_path, fake_checkpoint_dir, small_gpt, tied):
    restored = GPT(small_gpt.config).eval()
    if tied:
        small_gpt.lm_head.weight = small_gpt.transformer.wte.weight
        restored.lm_head.weight = restored.transformer.wte.weight
    torch.save({"model": small_gpt.state_dict()}, fake_checkpoint_dir / "lit_model.pth")
    convert_pretrained_checkpoint(fake_checkpoint_dir, tmp_path / "converted")

    load_checkpoint(L.Fabric(accelerator="cpu", devices=1), restored, tmp_path / "converted" / "lit_model.pth")
    torch.testing.assert_close(restored.state_dict(), small_gpt.state_dict(), atol=0, rtol=0)
    tokens = torch.tensor([[1, 3, 2, 7]])
    torch.testing.assert_close(restored(tokens), small_gpt(tokens), atol=0, rtol=0)
