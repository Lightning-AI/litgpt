# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from transformers import AutoTokenizer

import litgpt.config as config_module
from litgpt import PromptStyle, Tokenizer

# Tokenizer/config assets only — never weights, so `*.safetensors`/`*.bin` are skipped.
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
)


def _is_hf_skip_error(ex: Exception) -> bool:
    """Returns True for errors that should skip the test rather than fail it.

    Covers gated repos (401/403) and anonymous rate-limits (429) that occur when
    fork PRs have no HF_TOKEN and multiple CI jobs download concurrently.
    """
    if isinstance(ex, GatedRepoError):
        return True
    status = getattr(getattr(ex, "response", None), "status_code", None)
    return status in (401, 403, 429)


# @pytest.mark.flaky(reruns=3, rerun_except=["AssertionError", "assert", "TypeError"])
@pytest.mark.flaky(reruns=3, reruns_delay=120)
@pytest.mark.parametrize("config", config_module.configs, ids=[c["hf_config"]["name"] for c in config_module.configs])
def test_tokenizer_against_hf(config, tmp_path):
    config = config_module.Config(**config)

    repo_id = f"{config.hf_config['org']}/{config.hf_config['name']}"

    try:
        # Download only tokenizer/config files (no weights). `snapshot_download` raises a typed
        # `GatedRepoError`, so we skip gated repos cleanly instead of retrying for minutes on
        # fork PRs that have no HF_TOKEN.
        cache_dir = snapshot_download(repo_id, allow_patterns=list(_TOKENIZER_FILES), token=os.getenv("HF_TOKEN"))
        theirs = AutoTokenizer.from_pretrained(repo_id, token=os.getenv("HF_TOKEN"))
    except Exception as ex:
        # TODO: Resolve with Lightning Registry model for gated HF tokenizer tests.
        if not _is_hf_skip_error(ex):
            raise
        pytest.skip(f"{repo_id} is gated on Hugging Face and cannot be loaded without HF_TOKEN.")

    # litgpt's Tokenizer infers BOS from the directory name (e.g. `SmolLM2-*-Instruct`, `Llama-3*`),
    # so copy the files into a model-named dir, not the cache's commit-hash snapshot path.
    # Copy, not symlink: CI's relative HF_HOME makes the cache path relative, so symlinks would dangle.
    model_dir = tmp_path / config.hf_config["name"]
    model_dir.mkdir(parents=True, exist_ok=True)
    for file in Path(cache_dir).iterdir():
        if file.is_file():
            shutil.copy(file, model_dir / file.name)

    ours = Tokenizer(model_dir)

    assert ours.vocab_size == theirs.vocab_size
    if config.name == "Mixtral-8x22B-v0.1":
        pytest.xfail(reason="Mixtral certainly lists 32000 vocab in its config")
    else:
        assert ours.vocab_size == config.vocab_size

    if config.name.startswith(("falcon", "stablecode", "Qwen2.5", "QwQ", "Qwen3")):
        # even though their config defines it, it's set as None in HF
        assert isinstance(ours.bos_id, int)
        assert theirs.bos_token_id is None
    elif config.name.startswith("Falcon3"):
        if isinstance(ours.bos_id, int):
            assert theirs.bos_token_id is None
        else:
            assert ours.bos_id == theirs.bos_token_id is None
    else:
        assert ours.bos_id == theirs.bos_token_id

    if config.name.startswith("stablecode"):
        # even though their config defines it, it's set as None in HF
        assert ours.eos_id == 0
        assert ours.eos_id == theirs.eos_token_id or theirs.eos_token_id is None
    else:
        assert ours.eos_id == theirs.eos_token_id

    prompt = "Hello, readers of this test!"
    prompt = PromptStyle.from_config(config).apply(prompt)
    actual = ours.encode(prompt)
    add_special_tokens = not (theirs.bos_token is not None and prompt.startswith(theirs.bos_token))
    expected = theirs.encode(prompt, add_special_tokens=add_special_tokens)
    assert actual.tolist() == expected
    assert ours.decode(actual) == theirs.decode(expected, skip_special_tokens=True)

    if not config.name.startswith(("Mistral", "Mixtral")):
        decoded_output = "".join([ours.decode(x) for x in actual])
        if ours.apply_decoding_fix and decoded_output[0] == " ":
            decoded_output = decoded_output[1:]  # the "hack" adds an empty space to the beginning
        assert decoded_output == ours.decode(actual), type(theirs)


def test_tokenizer_input_validation():
    with pytest.raises(NotADirectoryError, match="The checkpoint directory does not exist"):
        Tokenizer("cocofruit")


def test_tokenizer_config_without_tokenizer_class(tmp_path):
    HFTokenizer(BPE()).save(str(tmp_path / "tokenizer.json"))
    with open(tmp_path / "tokenizer_config.json", "w", encoding="utf-8") as fp:
        json.dump({"add_bos_token": False}, fp)

    tokenizer = Tokenizer(tmp_path)

    assert tokenizer.apply_decoding_fix is False


@pytest.mark.parametrize("use_bos_by_default", (True, False))
@pytest.mark.parametrize("encode_use_bos", (None, True, False))
@pytest.mark.parametrize("encode_use_eos", (True, False))
@pytest.mark.parametrize("processor_returns_bos", (True, False))
@pytest.mark.parametrize("fake_return_ids", ([], [34, 8, 17, 2]))
def test_tokenizer_bos_eos(
    tmp_path, use_bos_by_default, encode_use_bos, encode_use_eos, processor_returns_bos, fake_return_ids
):
    # let `Tokenizers` create a proper (albeit empty) vocab in json format
    HFTokenizer(BPE()).save(str(tmp_path / "tokenizer.json"))

    tokenizer = Tokenizer(tmp_path)
    tokenizer.bos_id = 0
    tokenizer.eos_id = 1
    tokenizer.use_bos = use_bos_by_default

    if processor_returns_bos:
        fake_return_ids = [tokenizer.bos_id] + fake_return_ids
    fake_return_ids = SimpleNamespace(**dict(ids=fake_return_ids))

    with mock.patch.object(tokenizer.processor, "encode", return_value=fake_return_ids):
        tokens = tokenizer.encode("Hello world", bos=encode_use_bos, eos=encode_use_eos).tolist()

    if encode_use_bos or (encode_use_bos is None and use_bos_by_default):
        assert tokens[0] == tokenizer.bos_id
    else:
        assert not tokens or tokens[0] != tokenizer.bos_id

    if encode_use_eos:
        assert tokens[-1] == tokenizer.eos_id
    else:
        assert not tokens or tokens[-1] != tokenizer.eos_id

    # both `bos` and `eos` should either not be found or occur only once at the begging (bos)
    # or at the end (eos) of the tokens sequence
    assert max([id for id, token in enumerate(tokens) if token == tokenizer.bos_id], default=0) == 0
    assert max([id for id, token in enumerate(tokens[::-1]) if token == tokenizer.eos_id], default=0) == 0


def test_tokenizer_no_duplicate_bos_with_template_post_processor(tmp_path):
    """Regression test for #1682: HF tokenizers with a BOS TemplateProcessing post-processor
    must not emit a duplicate BOS token when encoding a prompt that already starts with BOS
    (such as Llama3 prompt style), nor retain BOS when bos=False."""
    from tokenizers import AddedToken
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    from litgpt.data.base import SFTDataset
    from litgpt.prompts import Llama3

    model_dir = tmp_path / "Meta-Llama-3.1-8B-Instruct"
    model_dir.mkdir()
    vocab = {
        "<unk>": 0,
        "hello": 1,
        "world": 2,
        "You": 3,
        "are": 4,
        "a": 5,
        "helpful": 6,
        "assistant": 7,
        "system": 8,
        "user": 9,
        "ok": 10,
    }
    hf = HFTokenizer(WordLevel(vocab, unk_token="<unk>"))
    hf.pre_tokenizer = Whitespace()
    hf.add_special_tokens(
        [
            AddedToken("<|begin_of_text|>", special=True),
            AddedToken("<|end_of_text|>", special=True),
            AddedToken("<|start_header_id|>", special=True),
            AddedToken("<|end_header_id|>", special=True),
            AddedToken("<|eot_id|>", special=True),
        ]
    )
    bos_id = hf.token_to_id("<|begin_of_text|>")
    start_header_id = hf.token_to_id("<|start_header_id|>")
    hf.post_processor = TemplateProcessing(
        single="<|begin_of_text|>:0 $A:0",
        pair="<|begin_of_text|>:0 $A:0 <|begin_of_text|>:1 $B:1",
        special_tokens=[("<|begin_of_text|>", bos_id)],
    )
    hf.save(str(model_dir / "tokenizer.json"))
    with open(model_dir / "tokenizer_config.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|eot_id|>",
                "tokenizer_class": "PreTrainedTokenizerFast",
            },
            fp,
        )

    tokenizer = Tokenizer(model_dir)
    assert tokenizer.use_bos is True
    assert tokenizer.bos_id == bos_id

    prompt = Llama3().apply("hello world")
    encoded = tokenizer.encode(prompt).tolist()
    assert encoded[0] == bos_id
    assert encoded[1] == start_header_id
    assert encoded.count(bos_id) == 1

    encoded_no_bos = tokenizer.encode(prompt, bos=False).tolist()
    assert encoded_no_bos[0] == start_header_id
    assert bos_id not in encoded_no_bos

    plain = tokenizer.encode("hello world").tolist()
    assert plain[0] == bos_id
    assert plain.count(bos_id) == 1

    plain_no_bos = tokenizer.encode("hello world", bos=False).tolist()
    assert bos_id not in plain_no_bos

    dataset = SFTDataset([{"instruction": "hello", "output": "ok"}], tokenizer, prompt_style=Llama3())
    sample = dataset[0]
    input_ids = sample["input_ids"].tolist()
    assert input_ids[0] == bos_id
    assert input_ids[1] == start_header_id
    assert input_ids.count(bos_id) == 1
    assert input_ids[-1] == tokenizer.eos_id
