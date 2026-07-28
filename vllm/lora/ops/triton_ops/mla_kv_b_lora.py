# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Factored LoRA corrections for absorbed MLA ``kv_b_proj`` paths."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_RANK = 16
_BLOCK_K = 32
_BLOCK_N = 32


@triton.jit
def _mla_kv_b_lora_kernel(
    x_ptr,
    lora_a_ptr,
    lora_b_ptr,
    token_lora_mapping_ptr,
    token_to_seq_ptr,
    query_start_loc_ptr,
    adapter_enabled_ptr,
    output_ptr,
    num_heads,
    token_mapping_numel,
    num_sequences,
    token_mapping_offset,
    K: tl.constexpr,
    N: tl.constexpr,
    head_stride,
    qk_nope_head_dim,
    max_loras,
    stride_x_token,
    stride_x_head,
    stride_x_k,
    stride_a_lora,
    stride_a_rank,
    stride_a_latent,
    stride_b_lora,
    stride_b_output,
    stride_b_rank,
    stride_o_token,
    stride_o_head,
    stride_o_n,
    QUERY_PATH: tl.constexpr,
    INDIRECT_MAPPING: tl.constexpr,
    B_OUTPUT_OFFSET: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token_head = tl.program_id(axis=0)
    token_idx = token_head // num_heads
    head_idx = token_head % num_heads

    if INDIRECT_MAPPING:
        seq_idx = tl.load(token_to_seq_ptr + token_idx)
        seq_valid = (seq_idx >= 0) & (seq_idx < num_sequences)
        safe_seq_idx = tl.where(seq_valid, seq_idx, 0)
        mapping_idx = token_mapping_offset + tl.load(query_start_loc_ptr + safe_seq_idx)
        mapping_valid = (
            seq_valid & (mapping_idx >= 0) & (mapping_idx < token_mapping_numel)
        )
    else:
        mapping_idx = token_mapping_offset + token_idx
        mapping_valid = (mapping_idx >= 0) & (mapping_idx < token_mapping_numel)

    safe_mapping_idx = tl.where(mapping_valid, mapping_idx, 0)
    lora_idx = tl.load(token_lora_mapping_ptr + safe_mapping_idx)
    valid = mapping_valid & (lora_idx >= 0) & (lora_idx < max_loras)
    safe_lora_idx = tl.where(valid, lora_idx, 0)
    enabled = tl.load(adapter_enabled_ptr + safe_lora_idx)
    valid = valid & (enabled != 0)

    if valid:
        offs_r = tl.arange(0, BLOCK_R)
        rank_vec = tl.zeros((BLOCK_R,), dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        for k_lo in range(0, K, BLOCK_K):
            cur_k = k_lo + offs_k
            k_mask = cur_k < K
            x = tl.load(
                x_ptr
                + token_idx * stride_x_token
                + head_idx * stride_x_head
                + cur_k * stride_x_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            if QUERY_PATH:
                first_factor = tl.load(
                    lora_b_ptr
                    + safe_lora_idx * stride_b_lora
                    + (head_idx * head_stride + cur_k[None, :]) * stride_b_output
                    + offs_r[:, None] * stride_b_rank,
                    mask=k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                first_factor = tl.load(
                    lora_a_ptr
                    + safe_lora_idx * stride_a_lora
                    + offs_r[:, None] * stride_a_rank
                    + cur_k[None, :] * stride_a_latent,
                    mask=k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            rank_vec += tl.sum(first_factor * x[None, :], axis=1)

        offs_n = tl.arange(0, BLOCK_N)
        for n_lo in range(0, N, BLOCK_N):
            cur_n = n_lo + offs_n
            n_mask = cur_n < N
            if QUERY_PATH:
                second_factor = tl.load(
                    lora_a_ptr
                    + safe_lora_idx * stride_a_lora
                    + offs_r[:, None] * stride_a_rank
                    + cur_n[None, :] * stride_a_latent,
                    mask=n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                second_factor = tl.load(
                    lora_b_ptr
                    + safe_lora_idx * stride_b_lora
                    + (head_idx * head_stride + B_OUTPUT_OFFSET + cur_n[None, :])
                    * stride_b_output
                    + offs_r[:, None] * stride_b_rank,
                    mask=n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            correction = tl.sum(second_factor * rank_vec[:, None], axis=0)
            output_offsets = (
                token_idx * stride_o_token
                + head_idx * stride_o_head
                + cur_n * stride_o_n
            )
            base = tl.load(output_ptr + output_offsets, mask=n_mask, other=0.0).to(
                tl.float32
            )
            tl.store(output_ptr + output_offsets, base + correction, mask=n_mask)


def _validate_inputs(
    x: torch.Tensor,
    output: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    qk_nope_head_dim: int,
    v_head_dim: int,
    *,
    query_path: bool,
    projection_path: bool = False,
    token_mapping_offset: int = 0,
    token_to_seq: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> tuple[int, int]:
    if not current_platform.is_cuda() or not x.is_cuda:
        raise NotImplementedError("Absorbed MLA kv_b LoRA requires the CUDA backend.")
    tensors = [x, output, lora_a, lora_b, token_lora_mapping, adapter_enabled]
    if token_to_seq is not None:
        tensors.append(token_to_seq)
    if query_start_loc is not None:
        tensors.append(query_start_loc)
    if any(t.device != x.device for t in tensors):
        raise ValueError("Absorbed MLA kv_b LoRA tensors must share one device.")
    if x.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("Absorbed MLA kv_b LoRA requires BF16 activations.")
    if lora_a.dtype != torch.bfloat16 or lora_b.dtype != torch.bfloat16:
        raise ValueError("Absorbed MLA kv_b LoRA requires BF16 factors.")
    if adapter_enabled.dtype != torch.bool:
        raise ValueError("MLA LoRA adapter-enabled metadata must be boolean.")
    if x.ndim != 3 or output.ndim != 3:
        raise ValueError("Absorbed MLA kv_b LoRA expects rank-three activations.")
    num_tokens, num_heads, input_dim = x.shape
    if output.shape[:2] != (num_tokens, num_heads):
        raise ValueError("Absorbed MLA kv_b LoRA token/head geometry mismatch.")
    if lora_a.ndim != 4 or lora_b.ndim != 4:
        raise ValueError("Absorbed MLA kv_b LoRA factors must be stacked 4D tensors.")
    max_loras = lora_a.shape[0]
    kv_lora_rank = lora_a.shape[-1]
    if max_loras == 0 or kv_lora_rank == 0:
        raise ValueError("Absorbed MLA kv_b LoRA stacks must be non-empty.")
    if (
        not isinstance(qk_nope_head_dim, int)
        or not isinstance(v_head_dim, int)
        or qk_nope_head_dim <= 0
        or v_head_dim <= 0
    ):
        raise ValueError("Absorbed MLA kv_b LoRA dimensions must be positive.")
    head_stride = qk_nope_head_dim + v_head_dim
    expected_b_shape = (max_loras, 1, num_heads * head_stride, _RANK)
    if tuple(lora_a.shape[:3]) != (max_loras, 1, _RANK):
        raise ValueError(
            f"Expected rank-{_RANK} MLA LoRA A, got {tuple(lora_a.shape)}."
        )
    if tuple(lora_b.shape) != expected_b_shape:
        raise ValueError(
            f"Expected MLA LoRA B shape {expected_b_shape}, got {tuple(lora_b.shape)}."
        )
    if query_path and projection_path:
        raise ValueError("MLA kv_b LoRA projection mode is ambiguous.")
    if query_path:
        expected_input_dim, expected_output_dim = qk_nope_head_dim, kv_lora_rank
    elif projection_path:
        expected_input_dim, expected_output_dim = kv_lora_rank, head_stride
    else:
        expected_input_dim, expected_output_dim = kv_lora_rank, v_head_dim
    if input_dim != expected_input_dim or output.shape[-1] != expected_output_dim:
        raise ValueError("Absorbed MLA kv_b LoRA projection geometry mismatch.")
    if (
        token_lora_mapping.ndim != 1
        or token_lora_mapping.dtype not in (torch.int32, torch.int64)
        or not token_lora_mapping.is_contiguous()
    ):
        raise ValueError("Token LoRA mapping must be contiguous int32 or int64.")
    if not isinstance(token_mapping_offset, int) or token_mapping_offset < 0:
        raise ValueError("Token LoRA mapping offset must be a non-negative integer.")
    if (token_to_seq is None) != (query_start_loc is None):
        raise ValueError(
            "Context MLA projection requires token-to-sequence and "
            "query-start metadata."
        )
    if token_to_seq is None:
        if token_mapping_offset + num_tokens > token_lora_mapping.numel():
            raise ValueError("Token LoRA mapping does not cover the MLA input.")
    else:
        assert query_start_loc is not None
        for metadata, name in (
            (token_to_seq, "token-to-sequence"),
            (query_start_loc, "query-start"),
        ):
            if (
                metadata.ndim != 1
                or metadata.dtype not in (torch.int32, torch.int64)
                or not metadata.is_contiguous()
            ):
                raise ValueError(
                    f"MLA context {name} metadata must be contiguous int32 or int64."
                )
        if token_to_seq.numel() < num_tokens or query_start_loc.numel() < 2:
            raise ValueError("MLA context mapping metadata does not cover the input.")
        if token_mapping_offset >= token_lora_mapping.numel():
            raise ValueError("Token LoRA mapping offset is outside the active batch.")
    if tuple(adapter_enabled.shape) != (max_loras,):
        raise ValueError("MLA LoRA adapter-enabled metadata has an invalid shape.")
    if not lora_a.is_contiguous() or not lora_b.is_contiguous():
        raise ValueError("Absorbed MLA kv_b LoRA factors must be contiguous.")
    if not adapter_enabled.is_contiguous():
        raise ValueError("MLA LoRA adapter-enabled metadata must be contiguous.")
    return num_tokens, num_heads


def _run_mla_kv_b_lora(
    x: torch.Tensor,
    output: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    qk_nope_head_dim: int,
    v_head_dim: int,
    *,
    query_path: bool,
    projection_path: bool = False,
    token_mapping_offset: int = 0,
    token_to_seq: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> None:
    num_tokens, num_heads = _validate_inputs(
        x,
        output,
        lora_a,
        lora_b,
        token_lora_mapping,
        adapter_enabled,
        qk_nope_head_dim,
        v_head_dim,
        query_path=query_path,
        projection_path=projection_path,
        token_mapping_offset=token_mapping_offset,
        token_to_seq=token_to_seq,
        query_start_loc=query_start_loc,
    )
    if num_tokens == 0:
        return
    indirect_mapping = token_to_seq is not None
    if token_to_seq is None:
        token_to_seq = token_lora_mapping
    if query_start_loc is None:
        query_start_loc = token_lora_mapping
    _mla_kv_b_lora_kernel[(num_tokens * num_heads,)](
        x,
        lora_a,
        lora_b,
        token_lora_mapping,
        token_to_seq,
        query_start_loc,
        adapter_enabled,
        output,
        num_heads,
        token_lora_mapping.numel(),
        query_start_loc.numel() - 1 if indirect_mapping else 0,
        token_mapping_offset,
        x.shape[-1],
        output.shape[-1],
        qk_nope_head_dim + v_head_dim,
        qk_nope_head_dim,
        lora_a.shape[0],
        x.stride(0),
        x.stride(1),
        x.stride(2),
        lora_a.stride(0),
        lora_a.stride(2),
        lora_a.stride(3),
        lora_b.stride(0),
        lora_b.stride(2),
        lora_b.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        QUERY_PATH=query_path,
        INDIRECT_MAPPING=indirect_mapping,
        B_OUTPUT_OFFSET=0 if query_path or projection_path else qk_nope_head_dim,
        BLOCK_R=_RANK,
        BLOCK_K=_BLOCK_K,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
        num_stages=2,
    )


@torch.inference_mode()
def _mla_kv_b_lora_query(
    q_nope: torch.Tensor,
    output: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> None:
    _run_mla_kv_b_lora(
        q_nope,
        output,
        lora_a,
        lora_b,
        token_lora_mapping,
        adapter_enabled,
        qk_nope_head_dim,
        v_head_dim,
        query_path=True,
    )


@torch.inference_mode()
def _mla_kv_b_lora_value(
    attn_output: torch.Tensor,
    output: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> None:
    _run_mla_kv_b_lora(
        attn_output,
        output,
        lora_a,
        lora_b,
        token_lora_mapping,
        adapter_enabled,
        qk_nope_head_dim,
        v_head_dim,
        query_path=False,
    )


@torch.inference_mode()
def _mla_kv_b_lora_projection(
    kv_c_normed: torch.Tensor,
    output: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    adapter_enabled: torch.Tensor,
    token_mapping_offset: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> None:
    _run_mla_kv_b_lora(
        kv_c_normed,
        output,
        lora_a,
        lora_b,
        token_lora_mapping,
        adapter_enabled,
        qk_nope_head_dim,
        v_head_dim,
        query_path=False,
        projection_path=True,
        token_mapping_offset=token_mapping_offset,
    )


@torch.inference_mode()
def _mla_kv_b_lora_context_projection(
    kv_c_normed: torch.Tensor,
    output: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    token_to_seq: torch.Tensor,
    prefill_query_start_loc: torch.Tensor,
    adapter_enabled: torch.Tensor,
    token_mapping_offset: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> None:
    _run_mla_kv_b_lora(
        kv_c_normed,
        output,
        lora_a,
        lora_b,
        token_lora_mapping,
        adapter_enabled,
        qk_nope_head_dim,
        v_head_dim,
        query_path=False,
        projection_path=True,
        token_mapping_offset=token_mapping_offset,
        token_to_seq=token_to_seq,
        query_start_loc=prefill_query_start_loc,
    )


def _mla_kv_b_lora_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="mla_kv_b_lora_query",
    op_func=_mla_kv_b_lora_query,
    mutates_args=["output"],
    fake_impl=_mla_kv_b_lora_fake,
)
direct_register_custom_op(
    op_name="mla_kv_b_lora_value",
    op_func=_mla_kv_b_lora_value,
    mutates_args=["output"],
    fake_impl=_mla_kv_b_lora_fake,
)
direct_register_custom_op(
    op_name="mla_kv_b_lora_projection",
    op_func=_mla_kv_b_lora_projection,
    mutates_args=["output"],
    fake_impl=_mla_kv_b_lora_fake,
)
direct_register_custom_op(
    op_name="mla_kv_b_lora_context_projection",
    op_func=_mla_kv_b_lora_context_projection,
    mutates_args=["output"],
    fake_impl=_mla_kv_b_lora_fake,
)

mla_kv_b_lora_query = torch.ops.vllm.mla_kv_b_lora_query
mla_kv_b_lora_value = torch.ops.vllm.mla_kv_b_lora_value
mla_kv_b_lora_projection = torch.ops.vllm.mla_kv_b_lora_projection
mla_kv_b_lora_context_projection = torch.ops.vllm.mla_kv_b_lora_context_projection
