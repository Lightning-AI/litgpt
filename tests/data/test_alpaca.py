# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
from unittest.mock import Mock

import pytest
import requests

from litgpt.data import Alpaca
from litgpt.data.alpaca import download_if_missing
from litgpt.prompts import Alpaca as AlpacaPromptStyle


def test_alpaca(mock_tokenizer, alpaca_path):
    alpaca = Alpaca(val_split_fraction=0.5, download_dir=alpaca_path.parent, file_name=alpaca_path.name, num_workers=0)
    assert isinstance(alpaca.prompt_style, AlpacaPromptStyle)
    alpaca.connect(mock_tokenizer, batch_size=2, max_seq_length=10)
    alpaca.prepare_data()
    alpaca.setup()

    train_dataloader = alpaca.train_dataloader()
    val_dataloader = alpaca.val_dataloader()

    assert len(train_dataloader) == 6
    assert len(val_dataloader) == 6

    train_batch = next(iter(train_dataloader))
    val_batch = next(iter(val_dataloader))

    assert train_batch.keys() == val_batch.keys() == {"input_ids", "labels", "token_counts"}
    for key in ["input_ids", "labels"]:
        assert train_batch[key].shape == (2, 10), f"Unexpected shape for train_batch[{key}]"
        assert val_batch[key].shape == (2, 10), f"Unexpected shape for val_batch[{key}]"

    assert isinstance(train_dataloader.dataset.prompt_style, AlpacaPromptStyle)
    assert isinstance(val_dataloader.dataset.prompt_style, AlpacaPromptStyle)

    # has attributes from super class `LightningDataModule`
    assert alpaca.prepare_data_per_node


def _mock_response(monkeypatch, **kwargs):
    response = Mock(headers={}, **kwargs)
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    return response


def test_download_if_missing_success(tmp_path, monkeypatch):
    response = _mock_response(monkeypatch, text='{"data": 1}')
    file_path = tmp_path / "data.json"

    download_if_missing(file_path, "https://example.com/data.json")

    response.raise_for_status.assert_called_once_with()
    assert file_path.read_text(encoding="utf-8") == '{"data": 1}'
    assert not (tmp_path / "data.json.part").exists()


def test_download_if_missing_stream_success(tmp_path, monkeypatch):
    _mock_response(monkeypatch)
    requests.get.return_value.iter_content.return_value = [b"chunk1", b"chunk2"]
    file_path = tmp_path / "data.tar.gz"

    download_if_missing(file_path, "https://example.com/data.tar.gz", mode="wb", stream=True)

    assert file_path.read_bytes() == b"chunk1chunk2"
    assert not (tmp_path / "data.tar.gz.part").exists()


def test_download_if_missing_http_error_leaves_no_file(tmp_path, monkeypatch):
    response = _mock_response(monkeypatch, text="404 Not Found")
    response.raise_for_status.side_effect = requests.HTTPError("404 Client Error")
    file_path = tmp_path / "data.json"

    with pytest.raises(requests.HTTPError):
        download_if_missing(file_path, "https://example.com/data.json")

    assert not file_path.exists()
    assert not (tmp_path / "data.json.part").exists()


def test_download_if_missing_interrupted_leaves_no_file_and_retries(tmp_path, monkeypatch):
    def interrupted_chunks(chunk_size):
        yield b"partial"
        raise requests.ConnectionError("connection dropped")

    response = _mock_response(monkeypatch)
    response.iter_content.side_effect = interrupted_chunks
    file_path = tmp_path / "data.tar.gz"

    with pytest.raises(requests.ConnectionError):
        download_if_missing(file_path, "https://example.com/data.tar.gz", mode="wb", stream=True)

    assert not file_path.exists()
    assert not (tmp_path / "data.tar.gz.part").exists()

    # the next call downloads again instead of treating the partial file as complete
    response.iter_content.side_effect = None
    response.iter_content.return_value = [b"complete"]
    download_if_missing(file_path, "https://example.com/data.tar.gz", mode="wb", stream=True)
    assert file_path.read_bytes() == b"complete"


def test_download_if_missing_skips_existing_file(tmp_path, monkeypatch):
    get = Mock(side_effect=AssertionError("should not download"))
    monkeypatch.setattr(requests, "get", get)
    file_path = tmp_path / "data.json"
    file_path.write_text("already here", encoding="utf-8")

    download_if_missing(file_path, "https://example.com/data.json")

    assert file_path.read_text(encoding="utf-8") == "already here"
