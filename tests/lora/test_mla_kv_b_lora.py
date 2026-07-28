# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import (
    ColumnParallelLinearWithLoRA,
    ColumnParallelLinearWithShardedLoRA,
    LoRAMapping,
)
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.ops.triton_ops import (
    mla_kv_b_lora_context_projection,
    mla_kv_b_lora_projection,
    mla_kv_b_lora_query,
    mla_kv_b_lora_value,
)
from vllm.lora.ops.triton_ops.mla_kv_b_lora import _mla_kv_b_lora_query
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.model_executor.layers.attention.mla_attention import (
    _unwrap_mla_kv_b_proj,
    _use_absorbed_mla_optimization,
)
from vllm.platforms import current_platform

_RANK = 16
_CUDA_ONLY = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The absorbed MLA correction requires CUDA."
)


class _TestPunicaWrapper(PunicaWrapperBase):
    def add_shrink(self, *args, **kwargs):
        return None

    def add_expand(self, *args, **kwargs):
        return None

    def add_lora_embedding(self, *args, **kwargs):
        return None

    def add_lora_linear(self, *args, **kwargs):
        return None

    def add_lora_logits(self, *args, **kwargs):
        return None


def _empty_mla_wrapper(
    *,
    tp_rank: int = 2,
    tp_size: int = 4,
    max_loras: int = 2,
    fully_sharded: bool = False,
) -> ColumnParallelLinearWithLoRA:
    input_size = 12
    local_output_size = 18
    wrapper_cls = (
        ColumnParallelLinearWithShardedLoRA
        if fully_sharded
        else ColumnParallelLinearWithLoRA
    )
    wrapper = wrapper_cls.__new__(wrapper_cls)
    nn.Module.__init__(wrapper)
    wrapper.input_size = input_size
    wrapper.output_size = local_output_size
    wrapper.tp_rank = tp_rank
    wrapper.tp_size = tp_size
    wrapper.n_slices = 1
    wrapper.is_merged_col_linear = False
    wrapper.fully_sharded = fully_sharded
    wrapper._is_mla_kv_b_proj = True
    wrapper.lora_config = LoRAConfig(
        max_lora_rank=_RANK,
        max_cpu_loras=max_loras,
        max_loras=max_loras,
        lora_dtype=torch.bfloat16,
        fully_sharded_loras=fully_sharded,
    )
    resident_rank = _RANK // tp_size if fully_sharded else _RANK
    wrapper.lora_a_stacked = (
        torch.zeros(
            max_loras,
            1,
            resident_rank,
            input_size,
            dtype=torch.bfloat16,
        ),
    )
    wrapper.lora_b_stacked = (
        torch.zeros(
            max_loras,
            1,
            local_output_size,
            _RANK,
            dtype=torch.bfloat16,
        ),
    )
    wrapper._mla_kv_b_lora_a_stacked = (
        torch.zeros(
            max_loras,
            1,
            _RANK,
            input_size,
            dtype=torch.bfloat16,
        )
        if fully_sharded
        else wrapper.lora_a_stacked[0]
    )
    wrapper._mla_kv_b_adapter_enabled = torch.zeros(max_loras, dtype=torch.bool)
    wrapper._mla_kv_b_adapter_enabled_cpu = [False] * max_loras
    return wrapper


def _bf16_values(
    shape: tuple[int, ...], *, offset: int, scale: float, device: torch.device
) -> torch.Tensor:
    values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    values = ((values + offset) % 23 - 11) * scale
    return values.to(device=device, dtype=torch.bfloat16)


def _inputs(*, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_loras, num_heads = 3, 3
    latent_dim, nope_dim, value_dim = 41, 37, 35
    lora_a = _bf16_values(
        (num_loras, 1, _RANK, latent_dim),
        offset=3,
        scale=1 / 64,
        device=device,
    )
    lora_b = _bf16_values(
        (num_loras, 1, num_heads * (nope_dim + value_dim), _RANK),
        offset=7,
        scale=1 / 64,
        device=device,
    )
    adapter_enabled = torch.tensor([True, True, False], device=device)
    return lora_a, lora_b, adapter_enabled


def _reference(
    x: torch.Tensor,
    base: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    *,
    nope_dim: int,
    value_dim: int,
    query_path: bool,
) -> torch.Tensor:
    expected = base.float()
    num_heads = x.shape[1]
    head_factors = lora_b[:, 0].view(
        lora_b.shape[0], num_heads, nope_dim + value_dim, _RANK
    )
    for token_idx, lora_idx in enumerate(mapping.cpu().tolist()):
        if lora_idx < 0 or not bool(adapter_enabled[lora_idx].item()):
            continue
        a = lora_a[lora_idx, 0].float()
        if query_path:
            b_k = head_factors[lora_idx, :, :nope_dim].float()
            shrunk = torch.einsum("hp,hpr->hr", x[token_idx].float(), b_k)
            correction = torch.einsum("hr,rl->hl", shrunk, a)
        else:
            b_v = head_factors[lora_idx, :, nope_dim:].float()
            shrunk = torch.einsum("hl,rl->hr", x[token_idx].float(), a)
            correction = torch.einsum("hr,hvr->hv", shrunk, b_v)
        expected[token_idx].add_(correction)
    return expected.bfloat16()


def _projection_reference(
    x: torch.Tensor,
    base: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    *,
    nope_dim: int,
    value_dim: int,
) -> torch.Tensor:
    expected = base.float()
    num_heads = x.shape[1]
    head_factors = lora_b[:, 0].view(
        lora_b.shape[0], num_heads, nope_dim + value_dim, _RANK
    )
    for token_idx, lora_idx in enumerate(mapping.cpu().tolist()):
        if lora_idx < 0 or not bool(adapter_enabled[lora_idx].item()):
            continue
        a = lora_a[lora_idx, 0].float()
        shrunk = torch.einsum("hl,rl->hr", x[token_idx].float(), a)
        correction = torch.einsum("hr,hdr->hd", shrunk, head_factors[lora_idx].float())
        expected[token_idx].add_(correction)
    return expected.bfloat16()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("optimization_available", "correction_active", "expected"),
    [
        (True, False, True),
        (True, True, False),
        (False, False, False),
        (False, True, False),
    ],
)
def test_absorbed_query_and_dcp_shortcuts_only_bypass_for_active_correction(
    optimization_available: bool,
    correction_active: bool,
    expected: bool,
) -> None:
    # This gate is shared by fused query assembly and DCP project-before-merge.
    assert (
        _use_absorbed_mla_optimization(optimization_available, correction_active)
        is expected
    )


@pytest.mark.cpu_test
def test_b12x_fallback_unwraps_lora_layer() -> None:
    class BaseProjection:
        quant_method = object()

    class LoRAProjection:
        base_layer = BaseProjection()

    assert _unwrap_mla_kv_b_proj(LoRAProjection()) is LoRAProjection.base_layer


@_CUDA_ONLY
@pytest.mark.parametrize("query_path", [True, False], ids=["query", "value"])
def test_mla_kv_b_lora_matches_factored_numeric_oracle(query_path: bool) -> None:
    device = torch.device("cuda")
    num_tokens, num_heads = 5, 3
    latent_dim, nope_dim, value_dim = 41, 37, 35
    lora_a, lora_b, adapter_enabled = _inputs(device=device)
    mapping = torch.tensor([0, -1, 1, 2, 0], dtype=torch.int64, device=device)

    input_dim = nope_dim if query_path else latent_dim
    output_dim = latent_dim if query_path else value_dim
    x = _bf16_values(
        (num_tokens, num_heads, input_dim),
        offset=11,
        scale=1 / 32,
        device=device,
    )
    base = _bf16_values(
        (num_tokens, num_heads, output_dim),
        offset=17,
        scale=1 / 16,
        device=device,
    )
    actual = base.clone()
    expected = _reference(
        x,
        base,
        lora_a,
        lora_b,
        mapping,
        adapter_enabled,
        nope_dim=nope_dim,
        value_dim=value_dim,
        query_path=query_path,
    )

    op = mla_kv_b_lora_query if query_path else mla_kv_b_lora_value
    op(
        x,
        actual,
        lora_a,
        lora_b,
        mapping,
        adapter_enabled,
        nope_dim,
        value_dim,
    )

    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.02)
    # Base-only and resident-but-disabled tokens must retain their sentinels.
    torch.testing.assert_close(actual[1], base[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[3], base[3], rtol=0, atol=0)


@_CUDA_ONLY
@pytest.mark.parametrize("context_projection", [False, True], ids=["new", "context"])
def test_mla_kv_b_projection_uses_explicit_prefill_mapping(
    context_projection: bool,
) -> None:
    device = torch.device("cuda")
    num_heads = 3
    latent_dim, nope_dim, value_dim = 41, 37, 35
    lora_a, lora_b, adapter_enabled = _inputs(device=device)
    token_mapping = torch.tensor([2, 0, -1, 1], dtype=torch.int64, device=device)
    token_mapping_offset = 1

    if context_projection:
        num_tokens = 5
        token_to_seq = torch.tensor([0, 0, 1, 1, 1], device=device)
        prefill_query_start_loc = torch.tensor([0, 2, 3], device=device)
        effective_mapping = torch.tensor([0, 0, 1, 1, 1], device=device)
    else:
        num_tokens = 3
        token_to_seq = None
        prefill_query_start_loc = None
        effective_mapping = token_mapping[token_mapping_offset:][:num_tokens]

    latent = _bf16_values(
        (num_tokens, latent_dim),
        offset=13,
        scale=1 / 32,
        device=device,
    )
    x = latent.unsqueeze(1).expand(-1, num_heads, -1)
    base = _bf16_values(
        (num_tokens, num_heads, nope_dim + value_dim),
        offset=19,
        scale=1 / 16,
        device=device,
    )
    actual = base.clone()
    expected = _projection_reference(
        x,
        base,
        lora_a,
        lora_b,
        effective_mapping,
        adapter_enabled,
        nope_dim=nope_dim,
        value_dim=value_dim,
    )

    if context_projection:
        assert token_to_seq is not None
        assert prefill_query_start_loc is not None
        mla_kv_b_lora_context_projection(
            x,
            actual,
            lora_a,
            lora_b,
            token_mapping,
            token_to_seq,
            prefill_query_start_loc,
            adapter_enabled,
            token_mapping_offset,
            nope_dim,
            value_dim,
        )
    else:
        mla_kv_b_lora_projection(
            x,
            actual,
            lora_a,
            lora_b,
            token_mapping,
            adapter_enabled,
            token_mapping_offset,
            nope_dim,
            value_dim,
        )

    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.02)
    if not context_projection:
        torch.testing.assert_close(actual[1], base[1], rtol=0, atol=0)


@_CUDA_ONLY
@pytest.mark.parametrize("query_path", [True, False], ids=["query", "value"])
def test_mla_kv_b_lora_base_only_mapping_preserves_output(query_path: bool) -> None:
    device = torch.device("cuda")
    num_tokens, num_heads = 4, 3
    latent_dim, nope_dim, value_dim = 41, 37, 35
    lora_a, lora_b, adapter_enabled = _inputs(device=device)
    mapping = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
    input_dim = nope_dim if query_path else latent_dim
    output_dim = latent_dim if query_path else value_dim
    x = _bf16_values(
        (num_tokens, num_heads, input_dim),
        offset=5,
        scale=1 / 32,
        device=device,
    )
    sentinel = torch.full(
        (num_tokens, num_heads, output_dim),
        3.25,
        dtype=torch.bfloat16,
        device=device,
    )
    actual = sentinel.clone()

    op = mla_kv_b_lora_query if query_path else mla_kv_b_lora_value
    op(
        x,
        actual,
        lora_a,
        lora_b,
        mapping,
        adapter_enabled,
        nope_dim,
        value_dim,
    )

    torch.testing.assert_close(actual, sentinel, rtol=0, atol=0)


@pytest.mark.cpu_test
def test_mla_kv_b_lora_rejects_non_cuda_backend() -> None:
    nope_dim, value_dim, latent_dim = 4, 3, 5
    with pytest.raises(NotImplementedError, match="CUDA backend"):
        _mla_kv_b_lora_query(
            torch.zeros((1, 1, nope_dim), dtype=torch.bfloat16),
            torch.zeros((1, 1, latent_dim), dtype=torch.bfloat16),
            torch.zeros((1, 1, _RANK, latent_dim), dtype=torch.bfloat16),
            torch.zeros((1, 1, nope_dim + value_dim, _RANK), dtype=torch.bfloat16),
            torch.tensor([-1], dtype=torch.int64),
            torch.ones((1,), dtype=torch.bool),
            nope_dim,
            value_dim,
        )


@_CUDA_ONLY
@pytest.mark.parametrize(
    ("bad_dtype", "rank", "error"),
    [
        (torch.float16, _RANK, "BF16 activations"),
        (torch.bfloat16, 8, "rank-16"),
    ],
)
def test_mla_kv_b_lora_rejects_unsupported_dtype_and_rank(
    bad_dtype: torch.dtype, rank: int, error: str
) -> None:
    device = torch.device("cuda")
    nope_dim, value_dim, latent_dim = 4, 3, 5
    with pytest.raises(ValueError, match=error):
        mla_kv_b_lora_query(
            torch.zeros((1, 1, nope_dim), dtype=bad_dtype, device=device),
            torch.zeros((1, 1, latent_dim), dtype=torch.bfloat16, device=device),
            torch.zeros((1, 1, rank, latent_dim), dtype=torch.bfloat16, device=device),
            torch.zeros(
                (1, 1, nope_dim + value_dim, rank),
                dtype=torch.bfloat16,
                device=device,
            ),
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.ones((1,), dtype=torch.bool, device=device),
            nope_dim,
            value_dim,
        )


@pytest.mark.parametrize("fully_sharded", [False, True])
@pytest.mark.cpu_test
def test_mla_dummy_uses_exact_rank_and_global_b_before_wrapper_slicing(
    fully_sharded: bool,
) -> None:
    wrapper = _empty_mla_wrapper(fully_sharded=fully_sharded)
    host_model = nn.Module()
    host_model.add_module("kv_b_proj", wrapper)

    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.model = host_model
    manager.modules = {"kv_b_proj": wrapper}
    manager.packed_modules = {}
    manager.lora_config = wrapper.lora_config
    manager._match_target_modules = Mock(return_value=True)
    manager._get_punica_wrapper = Mock(return_value=object())

    assert manager.get_dummy_lora_warmup_rank(8) == _RANK
    dummy = manager.create_dummy_lora(1, 8, embedding_modules={})
    weights = dummy.loras["kv_b_proj"]

    assert dummy.rank == _RANK
    assert tuple(weights.lora_a.shape) == (_RANK, wrapper.input_size)
    assert tuple(weights.lora_b.shape) == (
        wrapper.output_size * wrapper.tp_size,
        _RANK,
    )

    wrapper.set_lora(0, weights.lora_a, weights.lora_b)
    assert wrapper._mla_kv_b_adapter_enabled_cpu == [True, False]
    assert tuple(wrapper.lora_b_stacked[0][0, 0].shape) == (
        wrapper.output_size,
        _RANK,
    )


@pytest.mark.cpu_test
def test_mla_wrapper_keeps_exact_real_factor_validation() -> None:
    wrapper = _empty_mla_wrapper()
    with pytest.raises(ValueError, match="exact BF16 rank-16 factors"):
        wrapper.set_lora(
            0,
            torch.zeros(8, wrapper.input_size, dtype=torch.bfloat16),
            torch.zeros(
                wrapper.output_size * wrapper.tp_size,
                8,
                dtype=torch.bfloat16,
            ),
        )


@pytest.mark.cpu_test
def test_mla_activity_gate_intersects_active_and_enabled_slots() -> None:
    wrapper = _empty_mla_wrapper()
    wrapper._mla_kv_b_adapter_enabled_cpu = [True, False]
    assert wrapper._mla_kv_b_adapter_enabled is not None
    wrapper._mla_kv_b_adapter_enabled[0] = True
    punica = _TestPunicaWrapper(
        max_num_batched_tokens=4,
        max_batches=2,
        device="cpu",
    )
    punica.token_mapping_meta = SimpleNamespace(no_lora_flag_cpu=torch.tensor(False))
    wrapper.punica_wrapper = punica

    punica.update_metadata(
        LoRAMapping(index_mapping=(22, 22), prompt_mapping=(22,)),
        lora_index_to_id=[11, 22],
        max_loras=2,
        vocab_size=128,
    )
    assert punica.active_lora_ids == frozenset({22})
    assert punica.active_lora_indices == frozenset({1})
    assert not wrapper.is_mla_kv_b_lora_active()

    punica.update_metadata(
        LoRAMapping(index_mapping=(11, 11), prompt_mapping=(11,)),
        lora_index_to_id=[11, 22],
        max_loras=2,
        vocab_size=128,
    )
    assert punica.active_lora_indices == frozenset({0})
    assert wrapper.is_mla_kv_b_lora_active()
