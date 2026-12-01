# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Validate the full BF16 checkpoint loader with FakeTensor CUDA devices."""

import json
from importlib import import_module
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
FakeTensorMode = import_module("torch._subclasses.fake_tensor").FakeTensorMode
checkpoint_loading = import_module("groot.vla.model.dreamzero.checkpoint_loading")

INDEX = "model.safetensors.index.json"
WEIGHT_MAP = {"weight": "a.safetensors", "bias": "b.safetensors"}


def write_index(root, weight_map=WEIGHT_MAP):
    (root / INDEX).write_text(json.dumps({"weight_map": weight_map}))


def fake_shard(path, device):
    if path.name == "a.safetensors":
        return {"weight": torch.empty((2, 3), dtype=torch.bfloat16, device=device)}
    return {"bias": torch.empty((2,), dtype=torch.bfloat16, device=device)}


@pytest.mark.parametrize("device", ["cuda:3", "cuda"])
def test_assigns_every_shard_to_the_worker_gpu(monkeypatch, tmp_path, device):
    write_index(tmp_path)
    loader = Mock(side_effect=fake_shard)
    monkeypatch.setattr(checkpoint_loading, "load_file", loader)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    with FakeTensorMode():
        model = torch.nn.Linear(3, 2, device="meta")
        checkpoint_loading.load_full_bf16_checkpoint(model, tmp_path, device)

    assert [call.kwargs["device"] for call in loader.call_args_list] == [
        "cuda:3",
        "cuda:3",
    ]
    assert [call.args[0].name for call in loader.call_args_list] == [
        "a.safetensors",
        "b.safetensors",
    ]
    for tensor in model.state_dict().values():
        assert tensor.device == torch.device("cuda:3")
        assert tensor.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("keys", "error"),
    [
        ({"weight": "a.safetensors"}, "Checkpoint keys do not match"),
        (
            {
                "weight": "a.safetensors",
                "bias": "b.safetensors",
                "extra": "a.safetensors",
            },
            "Unexpected",
        ),
        (
            {"weight": "../escape.safetensors", "bias": "b.safetensors"},
            "Invalid safetensors shard",
        ),
    ],
)
def test_rejects_invalid_index_before_gpu_reads(monkeypatch, tmp_path, keys, error):
    write_index(tmp_path, keys)
    loader = Mock()
    monkeypatch.setattr(checkpoint_loading, "load_file", loader)
    model = torch.nn.Linear(3, 2, device="meta")
    with pytest.raises(ValueError, match=error):
        checkpoint_loading.load_full_bf16_checkpoint(model, tmp_path, "cuda:3")
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("key", "does not match its index"),
        ("shape", "model shape or BF16 dtype"),
        ("dtype", "model shape or BF16 dtype"),
        ("device", "was not loaded on cuda:3"),
    ],
)
def test_rejects_bad_shard_without_assigning_it(monkeypatch, tmp_path, fault, error):
    write_index(tmp_path)

    def malformed_shard(_path, device):
        shape = (3, 2) if fault == "shape" else (2, 3)
        dtype = torch.float32 if fault == "dtype" else torch.bfloat16
        target = "cuda:4" if fault == "device" else device
        name = "extra" if fault == "key" else "weight"
        return {name: torch.empty(shape, dtype=dtype, device=target)}

    monkeypatch.setattr(checkpoint_loading, "load_file", malformed_shard)
    with FakeTensorMode():
        model = torch.nn.Linear(3, 2, device="meta")
        with pytest.raises(ValueError, match=error):
            checkpoint_loading.load_full_bf16_checkpoint(model, tmp_path, "cuda:3")
    assert model.weight.is_meta
