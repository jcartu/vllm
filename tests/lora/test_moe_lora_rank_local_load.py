# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import vllm.lora.model_manager as model_manager_module
from vllm.lora.layers import FusedMoEWithLoRA
from vllm.lora.lora_model import LoRAModel, MoEEPLoadSpec
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.peft_helper import PEFTHelper

_PREFIX = "base_model.model.model.layers.0.mlp"
_HIDDEN_SIZE = 12
_INTERMEDIATE_SIZE = 5
_LORA_RANK = 8
_MAX_LORA_RANK = 16
_TP_SIZE = 4
_GLOBAL_EXPERTS = 4
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _expert_key(expert: int | str, projection: str, factor: str) -> str:
    return f"{_PREFIX}.experts.{expert}.{projection}.lora_{factor}.weight"


def _module_name(expert: int, projection: str) -> str:
    return f"model.layers.0.mlp.experts.{expert}.{projection}"


def _encoded(shape: tuple[int, ...], offset: int) -> torch.Tensor:
    return torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(
        shape
    ) + float(offset)


def _expert_tensors(*, rank: int = _LORA_RANK) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    global_intermediate = _INTERMEDIATE_SIZE * _TP_SIZE
    projection_offsets = {"gate_proj": 1000, "up_proj": 2000, "down_proj": 3000}
    for expert in range(_GLOBAL_EXPERTS):
        for projection in _PROJECTIONS:
            offset = expert * 10000 + projection_offsets[projection]
            if projection in ("gate_proj", "up_proj"):
                a_shape = (rank, _HIDDEN_SIZE)
                b_shape = (global_intermediate, rank)
            else:
                a_shape = (rank, global_intermediate)
                b_shape = (_HIDDEN_SIZE, rank)
            tensors[_expert_key(expert, projection, "A")] = _encoded(a_shape, offset)
            tensors[_expert_key(expert, projection, "B")] = _encoded(
                b_shape, offset + 500
            )
    return tensors


def _expected_modules(*extra: str) -> set[str]:
    modules = {
        f"experts.{expert}.{projection}"
        for expert in range(_GLOBAL_EXPERTS)
        for projection in _PROJECTIONS
    }
    modules.update(extra)
    return modules


def _save_checkpoint(tmp_path, tensors: dict[str, torch.Tensor]):
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    return tmp_path


def _load(
    tmp_path,
    tensors: dict[str, torch.Tensor],
    spec: MoEEPLoadSpec,
    *,
    rank: int = _LORA_RANK,
    expected_modules: set[str] | None = None,
) -> LoRAModel:
    _save_checkpoint(tmp_path, tensors)
    return LoRAModel.from_local_checkpoint(
        str(tmp_path),
        expected_modules or _expected_modules(),
        PEFTHelper(r=rank, lora_alpha=rank, target_modules=[]),
        lora_model_id=1,
        device="cpu",
        moe_ep_spec=spec,
    )


def _spec(
    tp_rank: int,
    *,
    fully_sharded: bool,
    ep_rank: int = 1,
    ep_size: int = 2,
    local_num_experts: int = 2,
) -> MoEEPLoadSpec:
    local_start = ep_rank * local_num_experts
    return MoEEPLoadSpec(
        ep_rank=ep_rank,
        ep_size=ep_size,
        local_num_experts=local_num_experts,
        global_num_experts=_GLOBAL_EXPERTS,
        tp_rank=tp_rank,
        tp_size=_TP_SIZE,
        fully_sharded=fully_sharded,
        hidden_size=_HIDDEN_SIZE,
        intermediate_size_per_partition=_INTERMEDIATE_SIZE,
        local_expert_ids=tuple(range(local_start, local_start + local_num_experts)),
    )


def _expected_tp_slice(
    tensor: torch.Tensor,
    projection: str,
    factor: str,
    tp_rank: int,
    *,
    fully_sharded: bool,
) -> torch.Tensor:
    if projection in ("gate_proj", "up_proj"):
        shard_dim = 0 if factor == "B" or fully_sharded else None
    else:
        shard_dim = 1 if factor == "A" else (0 if fully_sharded else None)
    if shard_dim is None:
        return tensor
    shard_size = tensor.shape[shard_dim] // _TP_SIZE
    return tensor.narrow(shard_dim, tp_rank * shard_size, shard_size)


@pytest.mark.parametrize("tp_rank", range(_TP_SIZE))
def test_fully_sharded_tp4_materializes_rank_owned_expert_slices(tmp_path, tp_rank):
    tensors = _expert_tensors()
    q_a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    q_b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    tensors[q_a_key] = _encoded((_LORA_RANK, _HIDDEN_SIZE), 90000)
    tensors[q_b_key] = _encoded((_HIDDEN_SIZE, _LORA_RANK), 91000)

    loaded = _load(
        tmp_path,
        tensors,
        _spec(tp_rank, fully_sharded=True),
        expected_modules=_expected_modules("q_proj"),
    )

    local_experts = (2, 3)
    expected_names = {
        _module_name(expert, projection)
        for expert in local_experts
        for projection in _PROJECTIONS
    }
    expected_names.add("model.layers.0.self_attn.q_proj")
    assert set(loaded.loras) == expected_names

    for expert in local_experts:
        for projection in _PROJECTIONS:
            weights = loaded.loras[_module_name(expert, projection)]
            for factor, actual in (("A", weights.lora_a), ("B", weights.lora_b)):
                source = tensors[_expert_key(expert, projection, factor)]
                expected = _expected_tp_slice(
                    source,
                    projection,
                    factor,
                    tp_rank,
                    fully_sharded=True,
                )
                torch.testing.assert_close(actual, expected)

    q_weights = loaded.loras["model.layers.0.self_attn.q_proj"]
    torch.testing.assert_close(q_weights.lora_a, tensors[q_a_key])
    torch.testing.assert_close(q_weights.lora_b, tensors[q_b_key])


@pytest.mark.parametrize("tp_rank", range(_TP_SIZE))
def test_non_fully_sharded_tp4_only_slices_partitioned_factors(tmp_path, tp_rank):
    tensors = _expert_tensors()
    loaded = _load(tmp_path, tensors, _spec(tp_rank, fully_sharded=False))

    for expert in (2, 3):
        for projection in _PROJECTIONS:
            weights = loaded.loras[_module_name(expert, projection)]
            for factor, actual in (("A", weights.lora_a), ("B", weights.lora_b)):
                expected = _expected_tp_slice(
                    tensors[_expert_key(expert, projection, factor)],
                    projection,
                    factor,
                    tp_rank,
                    fully_sharded=False,
                )
                torch.testing.assert_close(actual, expected)


def _empty_tp4_wrapper(*, tp_rank: int) -> FusedMoEWithLoRA:
    wrapper = FusedMoEWithLoRA.__new__(FusedMoEWithLoRA)
    nn.Module.__init__(wrapper)
    wrapper.moe_config = SimpleNamespace(
        hidden_dim=_HIDDEN_SIZE,
        intermediate_size_per_partition=_INTERMEDIATE_SIZE,
        num_local_experts=1,
        num_experts=_GLOBAL_EXPERTS,
    )
    wrapper.tp_rank = tp_rank
    wrapper.tp_size = _TP_SIZE
    wrapper.fully_sharded = True
    wrapper.enable_moe_shared_loras = False
    wrapper._w13_slices = 2
    wrapper.adapter_enabled = torch.zeros(2, dtype=torch.int)
    wrapper.w13_lora_a_stacked = tuple(
        torch.zeros(
            1,
            1,
            _MAX_LORA_RANK // _TP_SIZE,
            _HIDDEN_SIZE,
        )
        for _ in range(2)
    )
    wrapper.w13_lora_b_stacked = tuple(
        torch.zeros(1, 1, _INTERMEDIATE_SIZE, _MAX_LORA_RANK) for _ in range(2)
    )
    wrapper.w2_lora_a_stacked = (torch.zeros(1, 1, _MAX_LORA_RANK, _INTERMEDIATE_SIZE),)
    wrapper.w2_lora_b_stacked = (
        torch.zeros(1, 1, _HIDDEN_SIZE // _TP_SIZE, _MAX_LORA_RANK),
    )
    return wrapper


@pytest.mark.parametrize(
    "w13_a_layout", ["full", "rank-local"], ids=["full-a", "local-a"]
)
def test_rank8_w13_a_full_or_local_zero_pads_max16_resident_capacity(
    tmp_path, w13_a_layout
):
    tp_rank = 2
    tensors = _expert_tensors()
    loaded = _load(
        tmp_path,
        tensors,
        _spec(
            tp_rank,
            fully_sharded=True,
            ep_rank=2,
            local_num_experts=1,
            ep_size=4,
        ),
    )
    gate = loaded.loras[_module_name(2, "gate_proj")]
    up = loaded.loras[_module_name(2, "up_proj")]
    down = loaded.loras[_module_name(2, "down_proj")]
    expected_gate_a = gate.lora_a.unsqueeze(0)
    expected_up_a = up.lora_a.unsqueeze(0)
    if w13_a_layout == "full":
        gate_a = tensors[_expert_key(2, "gate_proj", "A")].unsqueeze(0)
        up_a = tensors[_expert_key(2, "up_proj", "A")].unsqueeze(0)
    else:
        gate_a = expected_gate_a
        up_a = expected_up_a
    lora_a = [
        gate_a,
        down.lora_a.unsqueeze(0),
        up_a,
    ]
    lora_b = [
        gate.lora_b.unsqueeze(0),
        down.lora_b.unsqueeze(0),
        up.lora_b.unsqueeze(0),
    ]

    wrapper = _empty_tp4_wrapper(tp_rank=tp_rank)
    wrapper.set_lora(0, lora_a, lora_b)

    local_rank = _LORA_RANK // _TP_SIZE
    assert wrapper.adapter_enabled.tolist() == [1, 0]
    torch.testing.assert_close(
        wrapper.w13_lora_a_stacked[0][0, :, :local_rank],
        expected_gate_a,
    )
    torch.testing.assert_close(
        wrapper.w13_lora_a_stacked[1][0, :, :local_rank],
        expected_up_a,
    )
    assert not torch.count_nonzero(wrapper.w13_lora_a_stacked[0][0, :, local_rank:])
    assert not torch.count_nonzero(wrapper.w13_lora_a_stacked[1][0, :, local_rank:])

    for resident, source in (
        (wrapper.w13_lora_b_stacked[0][0], lora_b[0]),
        (wrapper.w13_lora_b_stacked[1][0], lora_b[2]),
        (wrapper.w2_lora_b_stacked[0][0], lora_b[1]),
    ):
        torch.testing.assert_close(resident[..., :_LORA_RANK], source)
        assert not torch.count_nonzero(resident[..., _LORA_RANK:])
    torch.testing.assert_close(
        wrapper.w2_lora_a_stacked[0][0, :, :_LORA_RANK],
        lora_a[1],
    )
    assert not torch.count_nonzero(wrapper.w2_lora_a_stacked[0][0, :, _LORA_RANK:])


def test_fully_sharded_w13_a_rejects_rank_mismatched_with_paired_b():
    wrapper = _empty_tp4_wrapper(tp_rank=0)
    bad_a = torch.zeros(1, 4, _HIDDEN_SIZE)
    paired_b = torch.zeros(1, _INTERMEDIATE_SIZE, _LORA_RANK)

    with pytest.raises(ValueError, match="full rank 8 or its exact local rank 2"):
        wrapper._slice_w13_a(bad_a, paired_b)


@pytest.mark.parametrize(
    "bad_key, expected_module, message",
    [
        (
            _expert_key("not-an-index", "gate_proj", "A"),
            "experts.not-an-index.gate_proj",
            "expert index.*not a non-negative integer",
        ),
        (
            f"{_PREFIX}.experts.0.gate_proj.extra.lora_A.weight",
            "experts.0.gate_proj.extra",
            "Malformed 2D MoE LoRA key",
        ),
        (
            f"{_PREFIX}.experts.0.experts.1.gate_proj.lora_A.weight",
            "experts.0.experts.1.gate_proj",
            "expected exactly one 'experts' path component",
        ),
    ],
)
def test_rank_local_loader_rejects_malformed_numeric_expert_keys(
    tmp_path, bad_key, expected_module, message
):
    with pytest.raises(ValueError, match=message):
        _load(
            tmp_path,
            {bad_key: torch.ones(_LORA_RANK, _HIDDEN_SIZE)},
            _spec(0, fully_sharded=True),
            expected_modules={expected_module},
        )


@pytest.mark.parametrize(
    "shape, message",
    [
        ((_LORA_RANK, _HIDDEN_SIZE, 1), "must have two dimensions"),
        ((_LORA_RANK, _HIDDEN_SIZE + 1), "expected.*\\(8, 12\\)"),
    ],
)
def test_rank_local_loader_rejects_malformed_expert_shapes(tmp_path, shape, message):
    key = _expert_key(2, "gate_proj", "A")
    with pytest.raises(ValueError, match=message):
        _load(
            tmp_path,
            {key: torch.ones(shape)},
            _spec(0, fully_sharded=True),
        )


def test_rank_local_loader_rejects_indivisible_fully_sharded_rank(tmp_path):
    rank = 6
    key = _expert_key(2, "gate_proj", "A")
    with pytest.raises(ValueError, match="not divisible by tp_size=4"):
        _load(
            tmp_path,
            {key: _encoded((rank, _HIDDEN_SIZE), 0)},
            _spec(0, fully_sharded=True),
            rank=rank,
        )


def test_rank_local_loader_leaves_non_expert_and_3d_tensors_unchanged(tmp_path):
    q_a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    q_b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    fused_a_key = f"{_PREFIX}.experts.lora_A.weight"
    fused_b_key = f"{_PREFIX}.experts.lora_B.weight"
    base_a_key = f"{_PREFIX}.experts.base_layer.lora_A.weight"
    base_b_key = f"{_PREFIX}.experts.base_layer.lora_B.weight"
    tensors = {
        q_a_key: _encoded((_LORA_RANK, _HIDDEN_SIZE), 100),
        q_b_key: _encoded((_HIDDEN_SIZE, _LORA_RANK), 200),
        fused_a_key: _encoded((_GLOBAL_EXPERTS, _LORA_RANK, 20), 300),
        fused_b_key: _encoded((_GLOBAL_EXPERTS, _HIDDEN_SIZE, _LORA_RANK), 400),
        base_a_key: _encoded((_GLOBAL_EXPERTS, _LORA_RANK, _HIDDEN_SIZE), 500),
        base_b_key: _encoded((_GLOBAL_EXPERTS, 40, _LORA_RANK), 600),
    }

    loaded = _load(
        tmp_path,
        tensors,
        _spec(3, fully_sharded=True),
        expected_modules={"q_proj", "experts"},
    )

    expected = {
        "model.layers.0.self_attn.q_proj": (q_a_key, q_b_key),
        "model.layers.0.mlp.experts": (fused_a_key, fused_b_key),
        "model.layers.0.mlp.experts.base_layer": (base_a_key, base_b_key),
    }
    assert set(loaded.loras) == set(expected)
    for module_name, (a_key, b_key) in expected.items():
        torch.testing.assert_close(loaded.loras[module_name].lora_a, tensors[a_key])
        torch.testing.assert_close(loaded.loras[module_name].lora_b, tensors[b_key])


def test_round_robin_safetensors_filters_by_owned_expert_membership(tmp_path):
    tensors = _expert_tensors()
    spec = MoEEPLoadSpec(
        ep_rank=1,
        ep_size=2,
        local_num_experts=2,
        global_num_experts=_GLOBAL_EXPERTS,
        local_expert_ids=(1, 3),
    )

    loaded = _load(tmp_path, tensors, spec)

    assert spec.requires_rank_local_materialization
    assert set(loaded.loras) == {
        _module_name(expert, projection)
        for expert in (1, 3)
        for projection in _PROJECTIONS
    }
    for expert in (1, 3):
        for projection in _PROJECTIONS:
            weights = loaded.loras[_module_name(expert, projection)]
            torch.testing.assert_close(
                weights.lora_a,
                tensors[_expert_key(expert, projection, "A")],
            )
            torch.testing.assert_close(
                weights.lora_b,
                tensors[_expert_key(expert, projection, "B")],
            )


@pytest.mark.parametrize("suffix", ("bin", "pt"))
def test_rank_local_loader_rejects_eager_formats_before_loading(
    tmp_path, monkeypatch, suffix
):
    (tmp_path / f"adapter_model.{suffix}").touch()

    def _unexpected_torch_load(*args, **kwargs):
        raise AssertionError("torch.load must not run for rank-local adapters")

    monkeypatch.setattr(torch, "load", _unexpected_torch_load)
    with pytest.raises(ValueError, match="requires adapter_model.safetensors"):
        LoRAModel.from_local_checkpoint(
            str(tmp_path),
            _expected_modules(),
            PEFTHelper(
                r=_LORA_RANK,
                lora_alpha=_LORA_RANK,
                target_modules=[],
            ),
            lora_model_id=1,
            device="cpu",
            moe_ep_spec=_spec(0, fully_sharded=True),
        )


def test_rank_local_loader_rejects_tensorizer_before_deserialization(tmp_path):
    with pytest.raises(ValueError, match="requires adapter_model.safetensors"):
        LoRAModel.from_local_checkpoint(
            str(tmp_path),
            _expected_modules(),
            PEFTHelper(
                r=_LORA_RANK,
                lora_alpha=_LORA_RANK,
                target_modules=[],
            ),
            lora_model_id=1,
            device="cpu",
            tensorizer_config_dict={"tensorizer_dir": str(tmp_path)},
            moe_ep_spec=_spec(0, fully_sharded=True),
        )


def test_non_distributed_moe_spec_keeps_eager_checkpoint_support(tmp_path):
    q_a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    q_b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    tensors = {
        q_a_key: _encoded((_LORA_RANK, _HIDDEN_SIZE), 10),
        q_b_key: _encoded((_HIDDEN_SIZE, _LORA_RANK), 20),
    }
    torch.save(tensors, tmp_path / "adapter_model.bin")
    spec = MoEEPLoadSpec(
        ep_rank=0,
        ep_size=1,
        local_num_experts=_GLOBAL_EXPERTS,
        global_num_experts=_GLOBAL_EXPERTS,
    )

    loaded = LoRAModel.from_local_checkpoint(
        str(tmp_path),
        {"q_proj"},
        PEFTHelper(
            r=_LORA_RANK,
            lora_alpha=_LORA_RANK,
            target_modules=[],
        ),
        lora_model_id=1,
        device="cpu",
        moe_ep_spec=spec,
    )

    assert not spec.requires_rank_local_materialization
    torch.testing.assert_close(
        loaded.loras["model.layers.0.self_attn.q_proj"].lora_a,
        tensors[q_a_key],
    )
    torch.testing.assert_close(
        loaded.loras["model.layers.0.self_attn.q_proj"].lora_b,
        tensors[q_b_key],
    )


def test_fused_moe_lora_rejects_eplb_before_ownership_can_stale():
    wrapper = FusedMoEWithLoRA.__new__(FusedMoEWithLoRA)
    nn.Module.__init__(wrapper)
    wrapper.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=True,
            use_ep=True,
        )
    )

    with pytest.raises(ValueError, match="does not support EPLB"):
        wrapper._ep_check()


def _fake_moe_config(ep_size: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            ep_size=ep_size,
        )
    )


def _fake_runner(
    *,
    local_to_global: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        expert_local_to_global=local_to_global,
        expert_map=expert_map,
    )


class _Fake2DMoE:
    def __init__(self, **overrides):
        values = {
            "ep_rank": 1,
            "local_num_experts": 2,
            "global_num_experts": 4,
            "tp_rank": 3,
            "tp_size": 4,
            "fully_sharded": True,
            "hidden_size": 12,
            "intermediate_size_per_partition": 5,
            "use_ep": True,
            "enable_moe_shared_loras": False,
            "moe_config": _fake_moe_config(),
            "runner": _fake_runner(
                local_to_global=torch.tensor([2, 3]),
            ),
        }
        values.update(overrides)
        self.__dict__.update(values)


class _Fake3DMoE(_Fake2DMoE):
    pass


def _manager_with_fake_moe_modules(monkeypatch, modules):
    monkeypatch.setattr(model_manager_module, "FusedMoEWithLoRA", _Fake2DMoE)
    monkeypatch.setattr(model_manager_module, "FusedMoE3DWithLoRA", _Fake3DMoE)
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager._is_moe = True
    manager.modules = modules
    return manager


def _fake_3d_stack_module(
    *,
    global_num_experts: int,
    ep_rank: int,
    ep_size: int,
    expert_map: tuple[int, ...],
) -> _Fake3DMoE:
    local_num_experts = sum(local_slot >= 0 for local_slot in expert_map)
    module = _Fake3DMoE(
        ep_rank=ep_rank,
        local_num_experts=local_num_experts,
        global_num_experts=global_num_experts,
        moe_config=_fake_moe_config(ep_size=ep_size),
        runner=_fake_runner(expert_map=torch.tensor(expert_map)),
    )
    module.w13_lora_a_stacked = (torch.empty(1, local_num_experts, 1, 1),)
    return module


def _make_flat_3d_lora_weights(
    module_name: str,
    *,
    source_num_experts: int,
    adapter_rank: int,
    input_size: int,
    output_size: int,
    offset: int,
    declared_rank: int | None = None,
    is_local_profile: bool = False,
) -> tuple[LoRALayerWeights, torch.Tensor, torch.Tensor]:
    canonical_a = _encoded((source_num_experts, adapter_rank, input_size), offset)
    canonical_b = _encoded(
        (source_num_experts, output_size, adapter_rank), offset + 10000
    )
    weights = LoRALayerWeights(
        module_name=module_name,
        rank=declared_rank if declared_rank is not None else adapter_rank,
        lora_alpha=adapter_rank,
        lora_a=canonical_a.reshape(source_num_experts * adapter_rank, input_size),
        lora_b=canonical_b.permute(1, 2, 0)
        .contiguous()
        .reshape(output_size, adapter_rank * source_num_experts),
    )
    if is_local_profile:
        weights._is_local_moe_profile = True
    return weights, canonical_a, canonical_b


def _stack_3d_lora(
    module_name: str,
    module: _Fake3DMoE,
    adapter_rank: int,
    gate_up: LoRALayerWeights,
    down: LoRALayerWeights,
) -> None:
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.is_pooling_model = False
    manager._is_3d_moe_model = True
    manager.moe_load_spec = None
    lora_model = LoRAModel(
        1,
        adapter_rank,
        {
            module_name: down,
            module_name + ".base_layer": gate_up,
        },
    )
    manager._stack_moe_lora_weights(lora_model, module, module_name)


def _assert_stacked_3d_values(
    down: LoRALayerWeights,
    expected_a: tuple[torch.Tensor, torch.Tensor],
    expected_b: tuple[torch.Tensor, torch.Tensor],
) -> None:
    assert isinstance(down.lora_a, list)
    assert isinstance(down.lora_b, list)
    for actual, expected in zip(down.lora_a, expected_a):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(down.lora_b, expected_b):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    (
        "global_num_experts",
        "ep_rank",
        "ep_size",
        "expert_map",
        "local_expert_ids",
    ),
    [
        pytest.param(
            4,
            1,
            2,
            (-1, 0, -1, 1),
            (1, 3),
            id="non-contiguous-expert-map",
        ),
        pytest.param(
            5,
            2,
            3,
            (-1, -1, -1, -1, 0),
            (4,),
            id="uneven-final-rank",
        ),
    ],
)
def test_3d_stack_gathers_global_factors_in_local_slot_order(
    global_num_experts,
    ep_rank,
    ep_size,
    expert_map,
    local_expert_ids,
):
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    module = _fake_3d_stack_module(
        global_num_experts=global_num_experts,
        ep_rank=ep_rank,
        ep_size=ep_size,
        expert_map=expert_map,
    )
    gate_up, gate_up_a, gate_up_b = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=global_num_experts,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=100000,
    )
    down, down_a, down_b = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=global_num_experts,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=200000,
    )

    _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)

    expert_indices = torch.tensor(local_expert_ids)
    _assert_stacked_3d_values(
        down,
        (
            gate_up_a.index_select(0, expert_indices),
            down_a.index_select(0, expert_indices),
        ),
        (
            gate_up_b.index_select(0, expert_indices),
            down_b.index_select(0, expert_indices),
        ),
    )


def test_3d_stack_accepts_declared_already_local_profile_geometry():
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    local_num_experts = 2
    module = _fake_3d_stack_module(
        global_num_experts=4,
        ep_rank=1,
        ep_size=2,
        expert_map=(-1, 0, -1, 1),
    )
    gate_up, gate_up_a, gate_up_b = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=local_num_experts,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=300000,
        declared_rank=local_num_experts * adapter_rank,
        is_local_profile=True,
    )
    down, down_a, down_b = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=local_num_experts,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=400000,
        declared_rank=local_num_experts * adapter_rank,
        is_local_profile=True,
    )

    _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)

    _assert_stacked_3d_values(
        down,
        (gate_up_a, down_a),
        (gate_up_b, down_b),
    )


def test_3d_stack_accepts_marked_uneven_final_rank_profile():
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    module = _fake_3d_stack_module(
        global_num_experts=5,
        ep_rank=2,
        ep_size=3,
        expert_map=(-1, -1, -1, -1, 0),
    )
    gate_up, gate_up_a, gate_up_b = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=1,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=1100000,
        declared_rank=adapter_rank,
        is_local_profile=True,
    )
    down, down_a, down_b = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=1,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=1200000,
        declared_rank=adapter_rank,
        is_local_profile=True,
    )

    _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)

    _assert_stacked_3d_values(
        down,
        (gate_up_a, down_a),
        (gate_up_b, down_b),
    )


def test_3d_stack_rejects_local_sized_checkpoint_without_profile_rank():
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    module = _fake_3d_stack_module(
        global_num_experts=4,
        ep_rank=1,
        ep_size=2,
        expert_map=(-1, 0, -1, 1),
    )
    gate_up, _, _ = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=2,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=500000,
    )
    down, _, _ = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=2,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=600000,
    )

    with pytest.raises(ValueError, match="must contain all 4 global experts"):
        _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)


def test_3d_stack_rejects_a_b_source_cardinality_disagreement():
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    module = _fake_3d_stack_module(
        global_num_experts=4,
        ep_rank=1,
        ep_size=2,
        expert_map=(-1, 0, -1, 1),
    )
    gate_up, _, _ = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=4,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=700000,
    )
    gate_up.lora_b = gate_up.lora_b[:, : 2 * adapter_rank]
    down, _, _ = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=4,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=800000,
    )

    with pytest.raises(ValueError, match="same source expert cardinality"):
        _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)


def test_3d_stack_rejects_gate_down_source_cardinality_disagreement():
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    local_num_experts = 2
    module = _fake_3d_stack_module(
        global_num_experts=4,
        ep_rank=1,
        ep_size=2,
        expert_map=(-1, 0, -1, 1),
    )
    gate_up, _, _ = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=4,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=900000,
    )
    down, _, _ = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=local_num_experts,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=1000000,
        declared_rank=local_num_experts * adapter_rank,
        is_local_profile=True,
    )

    with pytest.raises(ValueError, match="same source expert cardinality"):
        _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)


def test_3d_stack_rejects_ambiguous_single_expert_local_geometry():
    module_name = "model.layers.0.mlp.experts"
    adapter_rank = 2
    module = _fake_3d_stack_module(
        global_num_experts=5,
        ep_rank=2,
        ep_size=3,
        expert_map=(-1, -1, -1, -1, 0),
    )
    gate_up, _, _ = _make_flat_3d_lora_weights(
        module_name + ".base_layer",
        source_num_experts=1,
        adapter_rank=adapter_rank,
        input_size=3,
        output_size=4,
        offset=1100000,
    )
    down, _, _ = _make_flat_3d_lora_weights(
        module_name,
        source_num_experts=1,
        adapter_rank=adapter_rank,
        input_size=4,
        output_size=3,
        offset=1200000,
    )

    with pytest.raises(ValueError, match="ambiguous"):
        _stack_3d_lora(module_name, module, adapter_rank, gate_up, down)


def test_moe_load_spec_accepts_uneven_explicit_ownership():
    spec = MoEEPLoadSpec(
        ep_rank=0,
        ep_size=3,
        local_num_experts=2,
        global_num_experts=5,
        local_expert_ids=(0, 3),
    )

    assert spec.local_expert_ids == (0, 3)
    assert spec.requires_rank_local_materialization


@pytest.mark.parametrize(
    ("local_expert_ids", "message"),
    [
        ((0,), "exactly local_num_experts"),
        ((0, 0), "must not contain duplicates"),
        ((0, 5), "global expert IDs"),
    ],
)
def test_moe_load_spec_rejects_incomplete_or_invalid_ownership(
    local_expert_ids, message
):
    with pytest.raises(ValueError, match=message):
        MoEEPLoadSpec(
            ep_rank=0,
            ep_size=3,
            local_num_experts=2,
            global_num_experts=5,
            local_expert_ids=local_expert_ids,
        )


def test_manager_carries_actual_ep_size_for_uneven_ownership(monkeypatch):
    uneven_layout = {
        "ep_rank": 0,
        "local_num_experts": 2,
        "global_num_experts": 5,
        "moe_config": _fake_moe_config(ep_size=3),
        "runner": _fake_runner(
            local_to_global=torch.tensor([0, 3]),
        ),
    }
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp": _Fake2DMoE(**uneven_layout),
            "model.layers.1.mlp": _Fake2DMoE(**uneven_layout),
            "model.layers.2.mlp": _Fake3DMoE(tp_rank=0),
        },
    )

    assert manager._build_moe_load_spec() == MoEEPLoadSpec(
        ep_rank=0,
        ep_size=3,
        local_num_experts=2,
        global_num_experts=5,
        tp_rank=3,
        tp_size=4,
        fully_sharded=True,
        hidden_size=12,
        intermediate_size_per_partition=5,
        local_expert_ids=(0, 3),
    )


def test_manager_rejects_inconsistent_rank_local_load_specs(monkeypatch):
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp": _Fake2DMoE(),
            "model.layers.1.mlp": _Fake2DMoE(tp_rank=2),
        },
    )

    with pytest.raises(ValueError, match="must share one load layout"):
        manager._build_moe_load_spec()


def test_manager_rejects_inconsistent_actual_ep_sizes(monkeypatch):
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp": _Fake2DMoE(),
            "model.layers.1.mlp": _Fake2DMoE(
                moe_config=_fake_moe_config(ep_size=3),
            ),
        },
    )

    with pytest.raises(ValueError, match="must share one load layout"):
        manager._build_moe_load_spec()


def test_manager_uses_round_robin_runner_ownership_and_packing_order(monkeypatch):
    round_robin_runner = _fake_runner(
        local_to_global=torch.tensor([1, 3]),
    )
    module = _Fake2DMoE(runner=round_robin_runner)
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp.experts": module,
            "model.layers.1.mlp.experts": _Fake2DMoE(
                runner=_fake_runner(
                    local_to_global=torch.tensor([1, 3]),
                )
            ),
        },
    )

    spec = manager._build_moe_load_spec()
    assert spec is not None
    assert spec.local_expert_ids == (1, 3)
    manager.moe_load_spec = spec

    module_names = [
        f"expert-{expert}.{projection}"
        for expert in range(_GLOBAL_EXPERTS)
        for projection in _PROJECTIONS
    ]
    assert manager._restrict_to_local_experts(
        "model.layers.0.mlp.experts", module_names
    ) == [
        f"expert-{expert}.{projection}"
        for expert in (1, 3)
        for projection in _PROJECTIONS
    ]


def test_manager_inverts_expert_map_and_packs_values_in_local_slot_order(
    tmp_path, monkeypatch
):
    module_name = "model.layers.0.mlp.experts"
    module = _Fake2DMoE(
        tp_rank=0,
        tp_size=1,
        fully_sharded=False,
        runner=_fake_runner(
            expert_map=torch.tensor([-1, 0, -1, 1]),
        ),
    )
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            module_name: module,
        },
    )
    spec = manager._build_moe_load_spec()
    assert spec is not None
    assert spec.local_expert_ids == (1, 3)
    manager.moe_load_spec = spec

    tensors = _expert_tensors()
    loaded = _load(tmp_path, tensors, spec)
    packing_projection_order = ("gate_proj", "down_proj", "up_proj")
    global_module_names = [
        _module_name(expert, projection)
        for expert in range(_GLOBAL_EXPERTS)
        for projection in packing_projection_order
    ]
    local_module_names = manager._restrict_to_local_experts(
        module_name, global_module_names
    )
    assert local_module_names == [
        _module_name(expert, projection)
        for expert in (1, 3)
        for projection in packing_projection_order
    ]

    packed = PackedLoRALayerWeights.pack_moe(
        [loaded.loras[name] for name in local_module_names],
        module_name,
    )
    for packed_index, projection in enumerate(packing_projection_order):
        actual_a = packed.lora_a[packed_index]
        actual_b = packed.lora_b[packed_index]
        assert actual_a is not None
        assert actual_b is not None
        torch.testing.assert_close(
            actual_a,
            torch.stack(
                [tensors[_expert_key(expert, projection, "A")] for expert in (1, 3)]
            ),
        )
        torch.testing.assert_close(
            actual_b,
            torch.stack(
                [tensors[_expert_key(expert, projection, "B")] for expert in (1, 3)]
            ),
        )


@pytest.mark.parametrize(
    ("expert_map", "message"),
    [
        (torch.tensor([0, 0, -1, 1]), "maps multiple global experts"),
        (torch.tensor([-1, 0, -1, 2]), "entries must be -1 or local slot IDs"),
        (torch.tensor([-1, 0, -1, -1]), "does not assign every local expert slot"),
        (torch.tensor([-1, 0, 1]), "one entry per global expert"),
    ],
)
def test_manager_rejects_malformed_expert_maps(monkeypatch, expert_map, message):
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp": _Fake2DMoE(
                runner=_fake_runner(expert_map=expert_map),
            ),
        },
    )

    with pytest.raises(ValueError, match=message):
        manager._build_moe_load_spec()


def test_manager_fails_closed_without_ep_ownership(monkeypatch):
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp": _Fake2DMoE(
                runner=_fake_runner(),
            ),
        },
    )

    with pytest.raises(
        ValueError, match="requires.*expert_local_to_global.*expert_map"
    ):
        manager._build_moe_load_spec()


def test_manager_rejects_inconsistent_ordered_expert_ownership(monkeypatch):
    manager = _manager_with_fake_moe_modules(
        monkeypatch,
        {
            "model.layers.0.mlp": _Fake2DMoE(
                runner=_fake_runner(
                    local_to_global=torch.tensor([1, 3]),
                )
            ),
            "model.layers.1.mlp": _Fake2DMoE(
                runner=_fake_runner(
                    local_to_global=torch.tensor([3, 1]),
                )
            ),
        },
    )

    with pytest.raises(ValueError, match="must share one load layout"):
        manager._build_moe_load_spec()
