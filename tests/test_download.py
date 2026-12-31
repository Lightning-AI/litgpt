# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
from unittest import mock

import huggingface_hub
import huggingface_hub.constants

from litgpt.scripts.download import download_from_hub


def test_download_from_hub_without_hf_transfer_support(monkeypatch, tmp_path, capsys):
    # `huggingface_hub>=1.0` does not define this constant
    monkeypatch.delattr(huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER", raising=False)
    snapshot_download = mock.Mock()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    download_from_hub("EleutherAI/pythia-14m", tokenizer_only=True, checkpoint_dir=tmp_path)

    snapshot_download.assert_called_once()
    assert snapshot_download.call_args.kwargs["local_dir"] == tmp_path / "EleutherAI" / "pythia-14m"
    assert not hasattr(huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER")
    assert "hf_transfer" not in capsys.readouterr().out
