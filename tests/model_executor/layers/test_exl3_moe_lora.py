# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.lora.layers.fused_moe as fused_moe_lora
import vllm.model_executor.layers.fused_moe.runner.moe_runner as moe_runner
import vllm.model_executor.layers.quantization.exl3 as exl3
from vllm.model_executor.layers.fused_moe import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.lora_context import (
    MoELoRAContext,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner


class _FakeAdapterPlan:
    def __init__(self, caps) -> None:
        routes = caps.max_tokens * caps.num_topk
        self.fc1 = torch.empty(
            routes,
            2 * caps.intermediate_size,
            dtype=torch.bfloat16,
        )
        self.activated = torch.empty(
            routes,
            caps.intermediate_size,
            dtype=torch.bfloat16,
        )
        self.fc2 = torch.empty(
            routes,
            caps.hidden_size,
            dtype=torch.bfloat16,
        )
        self.summed = torch.empty(
            caps.max_tokens,
            caps.hidden_size,
            dtype=torch.float32,
        )

    @staticmethod
    def scratch_specs():
        return [
            SimpleNamespace(
                shape=(64,),
                dtype=torch.uint8,
                device=torch.device("cpu"),
            )
        ]


class _FakeAdapterAPI:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.caps_kwargs: list[dict] = []
        self.plan_calls = 0
        self.plan_obj = None

    def Caps(self, **kwargs):
        self.caps_kwargs.append(kwargs)
        return SimpleNamespace(**kwargs)

    def plan(self, caps):
        self.plan_calls += 1
        self.plan_obj = _FakeAdapterPlan(caps)
        return self.plan_obj

    def bind(self, plan, **kwargs):
        self.events.append("bind")
        return SimpleNamespace(
            plan=plan,
            m=kwargs["a"].shape[0],
            topk=kwargs["topk_ids"].shape[1],
            kwargs=kwargs,
        )

    def run_fc1(self, *, binding):
        self.events.append("fc1")
        rows = binding.m * binding.topk
        output = binding.plan.fc1[:rows]
        output.zero_()
        return output

    def activation_output(self, *, binding):
        self.events.append("activation_output")
        return binding.plan.activated[: binding.m * binding.topk]

    def run_fc2(self, *, binding, activated):
        self.events.append("fc2")
        assert activated.data_ptr() == binding.plan.activated.data_ptr()
        output = binding.plan.fc2[: binding.m * binding.topk]
        output.zero_()
        return output

    def run_sum(self, *, binding, route_output):
        self.events.append("sum")
        assert route_output.data_ptr() == binding.plan.fc2.data_ptr()
        output = binding.plan.summed[: binding.m]
        output.fill_(3.0)
        return output


def _make_method(*, use_ep: bool = False) -> exl3.Exl3MoEMethod:
    quant_config = SimpleNamespace(bits=3, rank_sliced_metadata={"tp": 4})
    moe = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=use_ep),
    )
    return exl3.Exl3MoEMethod(quant_config, moe)


def _make_layer(*, capacity: int = 4, name: str = "model.layers.3.mlp.experts"):
    return SimpleNamespace(
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        expert_map=None,
        exl3_hidden_size=4,
        exl3_intermediate_size_per_partition=3,
        exl3_max_num_batched_tokens=capacity,
        exl3_tp_size=4,
        exl3_tp_rank=0,
        exl3_trellis_tile_config=(64, 128, 64, 128),
        exl3_trellis_weights=object(),
        hidden_size=4,
        local_num_experts=2,
        layer_name=name,
    )


def _make_lora_context(
    *, no_lora: bool = False, fully_sharded: bool = True
) -> MoELoRAContext:
    factor = torch.empty(1, dtype=torch.bfloat16)
    punica = SimpleNamespace(
        no_lora=no_lora,
        active_lora_ids=frozenset({7}),
    )
    return MoELoRAContext(
        w13_lora_a_stacked=(factor, factor),
        w13_lora_b_stacked=(factor, factor),
        w2_lora_a_stacked=(factor,),
        w2_lora_b_stacked=(factor,),
        adapter_enabled=torch.ones(2, dtype=torch.int32),
        max_loras=1,
        top_k=2,
        w13_num_slices=2,
        fully_sharded=fully_sharded,
        tp_rank=0,
        tp_size=4,
        local_num_experts=2,
        punica_wrapper=punica,
        use_tuned_config=False,
    )


def test_adapter_stages_are_ordered_and_w2_is_unweighted(monkeypatch) -> None:
    events: list[str] = []
    api = _FakeAdapterAPI(events)
    method = _make_method()
    layer = _make_layer()
    method.set_lora_context(_make_lora_context())
    monkeypatch.delenv("VLLM_EXL3_TRELLIS_BLOCK_M", raising=False)
    monkeypatch.setattr(exl3, "_RANK_SLICED_RUNTIMES", {})
    monkeypatch.setattr(exl3, "_SPARKINFER_TRELLIS_API", api)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def apply_w13(ctx, **kwargs):
        events.append("w13")
        assert kwargs["y"].data_ptr() == api.plan_obj.fc1.data_ptr()
        assert kwargs["w1"].stride() == (0, 0, 0)
        assert kwargs["w2"].stride() == (0, 0, 0)
        return None, None, None, None

    def apply_w2(ctx, **kwargs):
        events.append("w2")
        assert kwargs["mul_routed_weight"] is False
        assert kwargs["y"].data_ptr() == api.plan_obj.fc2.data_ptr()
        assert kwargs["x"].data_ptr() == api.plan_obj.activated.data_ptr()

    def apply_activation(activation, output, input):
        events.append("silu")
        assert activation == MoEActivation.SILU
        output.copy_(input[:, : output.shape[1]])
        return output

    monkeypatch.setattr(method, "apply_w13_lora", apply_w13)
    monkeypatch.setattr(method, "apply_w2_lora", apply_w2)
    monkeypatch.setattr(exl3, "apply_moe_activation", apply_activation)

    x = torch.ones(2, 4, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    topk_weights = torch.full((2, 2), 0.5, dtype=torch.float32)
    output = method._apply_rank_sliced_lora(layer, x, topk_weights, topk_ids)

    assert events == [
        "bind",
        "fc1",
        "w13",
        "activation_output",
        "silu",
        "fc2",
        "w2",
        "sum",
    ]
    assert output.dtype == torch.bfloat16
    assert torch.equal(output, torch.full_like(output, 3.0))
    assert api.caps_kwargs == [
        {
            "max_tokens": 4,
            "num_topk": 2,
            "num_experts": 2,
            "hidden_size": 4,
            "intermediate_size": 3,
            "route_num_experts": 2,
            "block_size_m": 8,
            "trellis_bits": 3,
            "tile_config": (64, 128, 64, 128),
            "input_dtype": torch.bfloat16,
            "device": torch.device("cpu"),
            "adapter_aware": True,
        }
    ]

    runtime = method._adapter_rank_sliced_runtime(layer, x, topk_ids)
    assert method._adapter_rank_sliced_runtime(layer, x, topk_ids) is runtime
    assert api.plan_calls == 1
    assert runtime["min_m"] == 1
    assert runtime["w1_shape"].data_ptr() == runtime["shape_storage"].data_ptr()
    assert runtime["w2_shape"].data_ptr() == runtime["shape_storage"].data_ptr()
    assert runtime["w1_shape"].stride() == (0, 0, 0)
    assert runtime["w2_shape"].stride() == (0, 0, 0)
    reductions = []

    def reduce_once(states):
        reductions.append(states)
        return states

    monkeypatch.setattr(
        moe_runner,
        "tensor_model_parallel_all_reduce",
        reduce_once,
    )
    runner = object.__new__(MoERunner)
    object.__setattr__(
        runner,
        "routed_experts",
        SimpleNamespace(quant_method=method),
    )
    object.__setattr__(
        runner,
        "moe_config",
        SimpleNamespace(
            is_sequence_parallel=False,
            skip_final_all_reduce=False,
            tp_size=4,
            ep_size=1,
        ),
    )
    reduced = runner._maybe_reduce_final_output(output, None)

    assert reduced is output
    assert len(reductions) == 1
    assert reductions[0] is output


def test_fc1_requires_dense_rows_when_hidden_exceeds_gate_up() -> None:
    routes = 4
    intermediate_size = 3
    hidden_size = 8
    storage = torch.empty(routes * hidden_size, dtype=torch.bfloat16)
    shared_stride_view = storage.as_strided(
        (routes, 2 * intermediate_size),
        (hidden_size, 1),
    )

    with pytest.raises(RuntimeError, match="returned stride"):
        exl3.Exl3MoEMethod._check_adapter_stage_tensor(
            "run_fc1",
            shared_stride_view,
            (routes, 2 * intermediate_size),
            torch.bfloat16,
            (2 * intermediate_size, 1),
        )

    dense_fc1 = storage[: routes * 2 * intermediate_size].view(
        routes, 2 * intermediate_size
    )
    exl3.Exl3MoEMethod._check_adapter_stage_tensor(
        "run_fc1",
        dense_fc1,
        (routes, 2 * intermediate_size),
        torch.bfloat16,
        (2 * intermediate_size, 1),
    )


class _FakeLegacyAPI:
    def __init__(self) -> None:
        self.events: list[str] = []

    def bind(self, plan, **kwargs):
        self.events.append("bind")
        return SimpleNamespace(a=kwargs["a"])

    def run(self, *, binding):
        self.events.append("run")
        return torch.ones_like(binding.a)

    def __getattr__(self, name):
        if name in {"run_fc1", "activation_output", "run_fc2", "run_sum"}:
            raise AssertionError(f"legacy dispatch entered staged symbol {name}")
        raise AttributeError(name)


def test_legacy_rank_sliced_dispatch_uses_monolithic_run_only(monkeypatch) -> None:
    method = _make_method()
    layer = _make_layer()
    api = _FakeLegacyAPI()
    runtime = {
        "api": api,
        "trellis_plan": object(),
        "trellis_scratch": torch.empty(1, dtype=torch.uint8),
        "prefill_plan": None,
        "prefill_scratch": None,
        "min_trellis_m": 1,
        "max_trellis_m": 4,
        "max_batched_tokens": 4,
    }
    monkeypatch.setattr(method, "_rank_sliced_runtime", lambda *args: runtime)

    x = torch.ones(2, 4, dtype=torch.bfloat16)
    ids = torch.zeros(2, 2, dtype=torch.long)
    weights = torch.full((2, 2), 0.5, dtype=torch.float32)
    output = method._apply_rank_sliced(layer, x, weights, ids)

    assert api.events == ["bind", "run"]
    assert torch.equal(output, torch.ones_like(x))


@pytest.mark.parametrize(
    ("no_lora", "layer_name"),
    [
        (True, "model.layers.3.mlp.experts"),
        (False, "model.layers.78.mlp.experts"),
    ],
)
def test_no_adapter_and_layer_78_dispatch_to_legacy(
    monkeypatch, no_lora: bool, layer_name: str
) -> None:
    method = _make_method()
    layer = _make_layer(name=layer_name)
    layer.exl3_is_draft = False
    method.set_lora_context(_make_lora_context(no_lora=no_lora))
    calls: list[str] = []

    def legacy(layer, x, weights, ids):
        calls.append("legacy")
        return torch.zeros(x.shape[0], 4, dtype=x.dtype)

    def staged(*args, **kwargs):
        raise AssertionError("base-only dispatch entered adapter stages")

    monkeypatch.setattr(method, "_apply_rank_sliced", legacy)
    monkeypatch.setattr(method, "_apply_rank_sliced_lora", staged)

    x = torch.ones(1, 4, dtype=torch.bfloat16)
    ids = torch.zeros(1, 2, dtype=torch.long)
    weights = torch.full((1, 2), 0.5, dtype=torch.float32)
    method.apply(layer, x, weights, ids, None, None)

    assert calls == ["legacy"]


def test_context_reads_live_no_lora_mapping_for_each_dispatch(monkeypatch) -> None:
    method = _make_method()
    layer = _make_layer()
    context = _make_lora_context(no_lora=False)
    method.set_lora_context(context)
    calls: list[str] = []

    def output_for(path, layer, x, weights, ids):
        calls.append(path)
        return torch.zeros(x.shape[0], layer.hidden_size, dtype=x.dtype)

    monkeypatch.setattr(
        method,
        "_apply_rank_sliced",
        lambda layer, x, weights, ids: output_for("legacy", layer, x, weights, ids),
    )
    monkeypatch.setattr(
        method,
        "_apply_rank_sliced_lora",
        lambda layer, x, weights, ids: output_for("staged", layer, x, weights, ids),
    )
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    ids = torch.zeros(1, 2, dtype=torch.long)
    weights = torch.full((1, 2), 0.5, dtype=torch.float32)

    for no_lora in (False, True, False):
        context.punica_wrapper.no_lora = no_lora
        method.apply(layer, x, weights, ids, None, None)

    assert calls == ["staged", "legacy", "staged"]


def test_adapter_path_rejects_capture_missing_stages_and_capacity(monkeypatch) -> None:
    method = _make_method()
    layer = _make_layer(capacity=1)
    method.set_lora_context(_make_lora_context())
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    ids = torch.zeros(1, 2, dtype=torch.long)
    monkeypatch.setattr(exl3, "_RANK_SLICED_RUNTIMES", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    with pytest.raises(RuntimeError, match="prohibited during CUDA graph capture"):
        method._adapter_rank_sliced_runtime(layer, x, ids)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        exl3,
        "_SPARKINFER_TRELLIS_API",
        SimpleNamespace(
            Caps=lambda **kwargs: None,
            plan=lambda caps: None,
            bind=lambda *args, **kwargs: None,
            run_fc1=lambda **kwargs: None,
            activation_output=lambda **kwargs: None,
            run_fc2=lambda **kwargs: None,
        ),
    )
    with pytest.raises(RuntimeError, match="run_sum"):
        method._adapter_rank_sliced_runtime(layer, x, ids)

    monkeypatch.setattr(
        method,
        "_adapter_rank_sliced_runtime",
        lambda *args: {"max_batched_tokens": 1},
    )
    too_many = torch.ones(2, 4, dtype=torch.bfloat16)
    too_many_ids = torch.zeros(2, 2, dtype=torch.long)
    too_many_weights = torch.full((2, 2), 0.5, dtype=torch.float32)
    with pytest.raises(ValueError, match="planned capacity"):
        method._apply_rank_sliced_lora(layer, too_many, too_many_weights, too_many_ids)


def test_adapter_path_fails_closed_outside_supported_envelope() -> None:
    layer = _make_layer()

    method = _make_method(use_ep=True)
    method.set_lora_context(_make_lora_context())
    with pytest.raises(NotImplementedError, match="expert parallelism"):
        method._validate_adapter_lora_context(
            layer, torch.ones(1, 4, dtype=torch.bfloat16), 2
        )

    method = _make_method()
    method.set_lora_context(_make_lora_context())
    with pytest.raises(TypeError, match="BF16 activations"):
        method._validate_adapter_lora_context(
            layer, torch.ones(1, 4, dtype=torch.float16), 2
        )

    method.set_lora_context(_make_lora_context(fully_sharded=False))
    with pytest.raises(NotImplementedError, match="fully_sharded_loras=True"):
        method._validate_adapter_lora_context(
            layer, torch.ones(1, 4, dtype=torch.bfloat16), 2
        )

    multi_adapter = _make_lora_context()
    multi_adapter.punica_wrapper.active_lora_ids = frozenset({7, 8})
    method.set_lora_context(multi_adapter)
    with pytest.raises(NotImplementedError, match="exactly one active adapter"):
        method._validate_adapter_lora_context(
            layer, torch.ones(1, 4, dtype=torch.bfloat16), 2
        )

    layer.exl3_tp_size = 2
    method.set_lora_context(_make_lora_context())
    with pytest.raises(NotImplementedError, match="TP4 only"):
        method._validate_adapter_lora_context(
            layer, torch.ones(1, 4, dtype=torch.bfloat16), 2
        )


def test_fused_moe_lora_retains_internal_quant_method(monkeypatch) -> None:
    contexts = []
    quant_method = SimpleNamespace(
        is_monolithic=False,
        supports_internal_lora=True,
        moe_quant_config=object(),
        set_lora_context=contexts.append,
    )
    routed_experts = SimpleNamespace(
        quant_method=quant_method,
        _ensure_moe_quant_config_init=lambda: None,
    )
    parallel = SimpleNamespace(
        use_ep=False,
        tp_size=4,
        tp_rank=0,
        ep_rank=0,
    )
    moe_config = SimpleNamespace(
        moe_parallel_config=parallel,
        hidden_dim=4,
        num_local_experts=2,
        num_experts=2,
        intermediate_size_per_partition=3,
        is_act_and_mul=True,
        experts_per_token=2,
    )
    replacements = []
    base_layer = SimpleNamespace(
        moe_config=moe_config,
        _shared_experts=None,
        routed_experts=routed_experts,
        _replace_quant_method=replacements.append,
    )
    monkeypatch.setattr(fused_moe_lora, "_get_lora_device", lambda layer: "cpu")
    monkeypatch.setattr(fused_moe_lora.envs, "VLLM_LORA_ENABLE_DUAL_STREAM", False)
    monkeypatch.setattr(fused_moe_lora.envs, "VLLM_TUNED_CONFIG_FOLDER", None)

    wrapper = fused_moe_lora.FusedMoEWithLoRA(base_layer)
    factor = torch.empty(1, dtype=torch.bfloat16)
    wrapper.w13_lora_a_stacked = (factor, factor)
    wrapper.w13_lora_b_stacked = (factor, factor)
    wrapper.w2_lora_a_stacked = (factor,)
    wrapper.w2_lora_b_stacked = (factor,)
    wrapper.adapter_enabled = torch.ones(2, dtype=torch.int32)
    wrapper.max_loras = 1
    wrapper.fully_sharded = True
    wrapper.enable_moe_shared_loras = False
    punica = SimpleNamespace(no_lora=False)

    wrapper.set_mapping(punica)
    wrapper.set_mapping(punica)

    assert replacements == []
    assert routed_experts.quant_method is quant_method
    assert wrapper._moe_kernel is None
    assert len(contexts) == 2
    assert contexts[0] is not contexts[1]
    assert contexts[0].no_lora is False
