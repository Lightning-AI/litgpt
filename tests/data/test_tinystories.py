import gzip
import io
import json
import random
import shutil
import tarfile

import pytest
import torch
from litdata import optimize
from litdata.streaming import StreamingDataset, TokensLoader
from torch.utils._pytree import tree_map


def tokenize(data):
    for story in data:
        yield torch.tensor(story)


def fake_chunk(path, data):
    optimize(
        fn=tokenize,
        inputs=[data] * len(data),
        output_dir=str(path),
        num_workers=1,
        chunk_bytes="200MB",
        item_loader=TokensLoader(),
    )


@pytest.mark.parametrize(
    ("max_seq_len", "expected"),
    [
        (2, [[0, 23, 15], [63, 0, 73], [5, 0, 1], [1999, 0, 13]]),
        (5, [[0, 23, 15, 63, 0, 73], [5, 0, 1, 1999, 0, 13]]),
        (6, [[0, 23, 15, 63, 0, 73, 5]]),
        (7, [[0, 23, 15, 63, 0, 73, 5, 0]]),
    ],
)
def test_pretok_dataset(tmp_path, max_seq_len, expected):
    fake_data = [0, 23, 15, 63, 0, 73, 5, 0, 1, 1999, 0, 13]
    assert len(fake_data) == 12
    fake_chunk(tmp_path, [fake_data])

    dataset = StreamingDataset(
        input_dir=str(tmp_path), item_loader=TokensLoader(block_size=max_seq_len + 1), shuffle=False, drop_last=False
    )
    actual = tree_map(torch.Tensor.tolist, list(dataset))
    assert actual == expected


def test_tokenize(tmp_path, monkeypatch):
    from litgpt.data.tinystories import tokenize

    story1, story2 = "foo bar", "    fun    "
    data = [{"story": story1}, {"story": story2}]
    shard_path = tmp_path / "data.json"
    with open(shard_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    class Tokenizer:
        bos_id = 0

        def encode(self, text, bos, eos):
            assert bos
            assert not eos
            return [self.bos_id] + [ord(c) for c in text]

    monkeypatch.setenv("DATA_OPTIMIZER_GLOBAL_RANK", "0")
    monkeypatch.setenv("DATA_OPTIMIZER_NUM_WORKERS", "1")
    data = tokenize(str(shard_path), Tokenizer())
    assert list(data) == [[0, 102, 111, 111, 32, 98, 97, 114], [0, 102, 117, 110]]


def test_tinystories_datamodule(tmp_path):
    from litgpt.data.tinystories import TinyStories

    data_dir = tmp_path / "tinystories"

    datamodule = TinyStories(data_dir, seed=42, num_workers=1)
    datamodule.connect(max_seq_length=2)

    # simulate `datamodule.prepare_data`
    train_data_dir = data_dir / "train"
    train_data_dir.mkdir(parents=True)
    fake_chunk(train_data_dir, [[12], [0, 23, 15, 63, 0], [73, 5, 0, 1, 1999, 0, 13]])

    datamodule.setup()

    tr_dataloader = datamodule.train_dataloader()
    tr_dataloader.shuffle = False

    actual = tree_map(torch.Tensor.tolist, list(tr_dataloader))

    # there is 1 sample per index in the data (13)
    assert actual == [
        [[73, 5, 0]],
        [[12, 0, 23]],
        [[5, 0, 1]],
        [[0, 73, 5]],
        [[1999, 0, 13]],
        [[0, 1, 1999]],
        [[1, 1999, 0]],
        [[0, 23, 15]],
        [[13, 12, 0]],
        [[63, 0, 73]],
        [[23, 15, 63]],
        [[15, 63, 0]],
        [[0, 13, 12]],
    ]


def _raw_story_archive(shard_count):
    rng = random.Random(42)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for shard in range(shard_count):
            payload = json.dumps([{"story": rng.randbytes(60_000).hex()}]).encode("utf-8")
            member = tarfile.TarInfo(f"{shard}.json")
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    return gzip.compress(archive.getvalue(), mtime=0)


@pytest.mark.skipif(shutil.which("tar") is None, reason="TinyStories requires tar")
def test_download_retries_after_incomplete_archive(tmp_path):
    from litgpt.data.tinystories import download

    archive = _raw_story_archive(4)
    cached = tmp_path / "TinyStories_all_data.tar.gz"
    shards = tmp_path / "TinyStories_all_data"
    cached.write_bytes(archive[: len(archive) * 3 // 5])

    with pytest.raises(RuntimeError, match="Could not unpack TinyStories"):
        download(tmp_path)
    assert not shards.exists()
    assert list(tmp_path.iterdir()) == [cached]

    cached.write_bytes(archive)
    shards.mkdir()  # recover an empty directory left by an older extraction attempt
    download(tmp_path)
    for path in sorted(shards.glob("*.json")):
        assert json.loads(path.read_text(encoding="utf-8"))[0]["story"]
    assert len(list(shards.glob("*.json"))) == 4

    # An already unpacked dataset does not need the archive, or a new download.
    cached.unlink()
    download(tmp_path)
    assert len(list(shards.glob("*.json"))) == 4


@pytest.mark.skipif(shutil.which("tar") is None, reason="TinyStories requires tar")
def test_download_rejects_an_archive_without_a_train_split(tmp_path):
    from litgpt.data.tinystories import download

    (tmp_path / "TinyStories_all_data.tar.gz").write_bytes(_raw_story_archive(1))
    with pytest.raises(RuntimeError, match="Expected at least two TinyStories shards"):
        download(tmp_path)
    assert not (tmp_path / "TinyStories_all_data").exists()
