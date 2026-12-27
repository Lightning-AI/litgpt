# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
import pytest

from litgpt.args import TrainArgs


def test_compute_warmup_iters():
    # warmup disabled
    train = TrainArgs(lr_warmup_steps=0, lr_warmup_fraction=0)
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=1000, train_dataloader=range(10)) == 0

    # lr_warmup_steps and lr_warmup_fraction both are not allowed
    with pytest.raises(ValueError, match="Can't provide both `--train.lr_warmup_fraction`"):
        TrainArgs(lr_warmup_steps=1, lr_warmup_fraction=0.2)

    # lr_warmup_fraction invalid range
    with pytest.raises(ValueError, match=" must be between 0 and 1"):
        TrainArgs(lr_warmup_steps=0, lr_warmup_fraction=1.1)

    # lr_warmup_steps
    train = TrainArgs(global_batch_size=1, micro_batch_size=1, lr_warmup_steps=100, lr_warmup_fraction=0)
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=1000, train_dataloader=range(10)) == 100
    # lr_warmup_steps multiplied by accumulation factor
    train.global_batch_size = 4
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=1000, train_dataloader=range(10)) == 400
    assert train.warmup_iters(devices=2, num_nodes=1, max_iters=1000, train_dataloader=range(10)) == 200
    # lr_warmup_steps truncated by max iters
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=120, train_dataloader=range(10)) == 120

    # lr_warmup_fraction
    train = TrainArgs(global_batch_size=1, micro_batch_size=1, lr_warmup_steps=0, lr_warmup_fraction=0.3)
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=1000, train_dataloader=range(100)) == 30
    # lr_warmup_fraction truncated by max iters
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=20, train_dataloader=range(100)) == 20
    # lr_warmup_fraction rounds up
    assert train.warmup_iters(devices=1, num_nodes=1, max_iters=1000, train_dataloader=range(5)) == 2


def test_batch_size_must_be_reachable_by_gradient_accumulation():
    # A divisible configuration keeps the existing behaviour.
    train = TrainArgs(global_batch_size=64, micro_batch_size=4)
    assert train.batch_size(devices=4, num_nodes=2) == 8
    assert train.gradient_accumulation_iters(devices=4, num_nodes=2) == 2

    # global_batch_size=10 on 4 devices used to train with an effective batch of 8.
    train = TrainArgs(global_batch_size=10, micro_batch_size=2)
    with pytest.raises(ValueError, match="effective global batch size of 8"):
        train.gradient_accumulation_iters(devices=4)

    # global_batch_size=64 with micro_batch_size=24 used to train with an effective batch of 48.
    train = TrainArgs(global_batch_size=64, micro_batch_size=24)
    with pytest.raises(ValueError, match="effective global batch size of 48"):
        train.gradient_accumulation_iters(devices=1)

    # A micro batch larger than the per-rank batch used to fail with a bare assertion.
    train = TrainArgs(global_batch_size=8, micro_batch_size=4)
    with pytest.raises(ValueError, match="effective global batch size of 0"):
        train.gradient_accumulation_iters(devices=4, num_nodes=2)


def test_batch_sizes_must_be_positive():
    with pytest.raises(ValueError, match="global_batch_size.*must be positive"):
        TrainArgs(global_batch_size=0)
    with pytest.raises(ValueError, match="micro_batch_size.*must be positive"):
        TrainArgs(micro_batch_size=0)
