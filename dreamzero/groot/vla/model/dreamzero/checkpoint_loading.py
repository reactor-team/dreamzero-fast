# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Load a full BF16 checkpoint directly onto the worker's CUDA device."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_full_bf16_checkpoint(
    model: torch.nn.Module, root: Path, device: str | torch.device
) -> None:
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Low-memory checkpoint loading requires a CUDA device.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(
            "Low-memory loading requires an indexed safetensors checkpoint."
        )
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise TypeError("The safetensors index must contain a weight_map object.")

    shapes = {name: tensor.shape for name, tensor in model.state_dict().items()}
    if weight_map.keys() != shapes.keys():
        missing = sorted(shapes.keys() - weight_map.keys())
        extra = sorted(weight_map.keys() - shapes.keys())
        raise ValueError(
            f"Checkpoint keys do not match the full model. Missing: {missing[:5]}. "
            f"Unexpected: {extra[:5]}."
        )

    names_by_shard: dict[str, set[str]] = defaultdict(set)
    for name, shard in weight_map.items():
        if (
            not isinstance(shard, str)
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"Invalid safetensors shard path: {shard!r}.")
        names_by_shard[shard].add(name)

    for shard, names in sorted(names_by_shard.items()):
        tensors = load_file(root / shard, device=str(target))
        if tensors.keys() != names:
            raise ValueError(f"Checkpoint shard {shard} does not match its index.")
        for name, tensor in tensors.items():
            if tensor.shape != shapes[name] or tensor.dtype != torch.bfloat16:
                raise ValueError(
                    f"Checkpoint tensor {name} does not match the model shape or BF16 dtype."
                )
            if tensor.device != target:
                raise ValueError(
                    f"Checkpoint tensor {name} was not loaded on {target}."
                )
        model.load_state_dict(tensors, strict=False, assign=True)
        del tensors

    if any(tensor.device != target for tensor in model.state_dict().values()):
        raise RuntimeError(f"The full checkpoint was not assigned to {target}.")
