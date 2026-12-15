# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

from pathlib import Path
from pprint import pprint

import torch

from litgpt.utils import copy_config_files, extend_checkpoint_dir, incremental_save


@torch.inference_mode()
def convert_pretrained_checkpoint(checkpoint_dir: Path, output_dir: Path) -> None:
    """Convert a checkpoint after pretraining.

    The pretrained checkpoint contains optimizer states and several other metadata that are not needed after training
    is finished. This script will export the state-dict of the model and place it in the chosen output folder,
    which then can be loaded by other scripts for inference, evaluation, etc.

    Args:
        checkpoint_dir: Path to a checkpoint directory produced by ``litgpt.pretrain``.
        output_dir: The output folder where the converted state-dict file and config files will be saved to.
    """
    checkpoint_dir = extend_checkpoint_dir(checkpoint_dir)
    pprint(locals())

    if output_dir.is_dir() and output_dir.glob("*"):
        raise FileExistsError(
            f"The output folder exists and is not empty: {str(output_dir)}."
            " Please delete it first or choose a different name."
        )

    checkpoint_file = checkpoint_dir / "lit_model.pth"
    output_checkpoint_file = output_dir / "lit_model.pth"

    # TODO: Consolidate sharded checkpoint if applicable
    print("Processing", checkpoint_file)
    full_checkpoint = torch.load(str(checkpoint_file), mmap=True)
    converted_state_dict = {}
    for param_name, param in full_checkpoint["model"].items():
        if not isinstance(param, torch.Tensor):
            raise TypeError(f"Expected a tensor for {param_name!r}, got {type(param).__name__}")
        if param.is_meta or param.layout != torch.strided:
            raise ValueError(
                f"Expected a materialized strided tensor for {param_name!r}, "
                f"got device={param.device}, layout={param.layout}"
            )
        # remove prefix for compiled model (if any)
        param_name = param_name.replace("_orig_mod.", "")
        converted_state_dict[param_name] = param

    output_dir.mkdir(parents=True)
    with incremental_save(output_checkpoint_file) as saver:
        print(f"Saving converted checkpoint to {str(output_checkpoint_file)}.")
        saver.save(converted_state_dict)

    copy_config_files(checkpoint_dir, output_dir)
