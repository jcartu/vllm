# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from dataclasses import dataclass, field

import safetensors
import torch

from vllm.logger import init_logger
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.utils import (
    get_lora_id,
    is_base_embedding_weights,
    parse_fine_tuned_lora_name,
)
from vllm.model_executor.model_loader.tensorizer import TensorizerConfig
from vllm.model_executor.models.utils import WeightsMapper
from vllm.utils.torch_utils import PIN_MEMORY

logger = init_logger(__name__)


@dataclass(frozen=True)
class MoEEPLoadSpec:
    """Per-rank loading metadata for one 2D FusedMoE LoRA layout.

    The expert-parallel fields and ordered local expert IDs allow non-local
    experts to be skipped and retained factors to be packed in local-slot
    order. The tensor-parallel fields describe the resident
    FusedMoEWithLoRA buffers so safetensors factors can be sliced before their
    payload is materialized.
    """

    ep_rank: int
    ep_size: int
    local_num_experts: int
    global_num_experts: int
    tp_rank: int = 0
    tp_size: int = 1
    fully_sharded: bool = False
    hidden_size: int | None = None
    intermediate_size_per_partition: int | None = None
    local_expert_ids: tuple[int, ...] | None = None
    _local_expert_id_set: frozenset[int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.local_num_experts <= 0 or self.global_num_experts <= 0:
            raise ValueError("MoE expert counts must be positive.")
        if self.ep_size <= 0:
            raise ValueError(f"ep_size must be positive, got {self.ep_size}.")
        if not 0 <= self.ep_rank < self.ep_size:
            raise ValueError(
                f"ep_rank must be in [0, {self.ep_size}), got {self.ep_rank}."
            )
        if self.ep_size == 1 and self.local_num_experts != self.global_num_experts:
            raise ValueError(
                "EP-disabled loading requires local_num_experts to equal "
                f"global_num_experts, got {self.local_num_experts} and "
                f"{self.global_num_experts}."
            )
        if self.tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}.")
        if not 0 <= self.tp_rank < self.tp_size:
            raise ValueError(
                f"tp_rank must be in [0, {self.tp_size}), got {self.tp_rank}."
            )
        local_expert_ids = self.local_expert_ids
        if local_expert_ids is None:
            if self.ep_size > 1:
                raise ValueError(
                    "EP loading requires explicit local_expert_ids in local-slot order."
                )
            local_expert_ids = tuple(range(self.global_num_experts))
        else:
            local_expert_ids = tuple(int(expert_id) for expert_id in local_expert_ids)
        if len(local_expert_ids) != self.local_num_experts:
            raise ValueError(
                "local_expert_ids must contain exactly local_num_experts "
                f"entries, got {len(local_expert_ids)} and "
                f"{self.local_num_experts}."
            )
        if len(set(local_expert_ids)) != len(local_expert_ids):
            raise ValueError("local_expert_ids must not contain duplicates.")
        if any(
            expert_id < 0 or expert_id >= self.global_num_experts
            for expert_id in local_expert_ids
        ):
            raise ValueError(
                "local_expert_ids must be global expert IDs in "
                f"[0, {self.global_num_experts}), got {local_expert_ids}."
            )
        object.__setattr__(self, "local_expert_ids", local_expert_ids)
        object.__setattr__(self, "_local_expert_id_set", frozenset(local_expert_ids))
        if (self.hidden_size is None) != (self.intermediate_size_per_partition is None):
            raise ValueError(
                "hidden_size and intermediate_size_per_partition must be "
                "provided together."
            )
        if self.tp_size > 1 and self.hidden_size is None:
            raise ValueError(
                "TP-aware MoE loading requires hidden_size and "
                "intermediate_size_per_partition."
            )
        if self.hidden_size is not None and self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}.")
        if (
            self.intermediate_size_per_partition is not None
            and self.intermediate_size_per_partition <= 0
        ):
            raise ValueError(
                "intermediate_size_per_partition must be positive, got "
                f"{self.intermediate_size_per_partition}."
            )
        if (
            self.fully_sharded
            and self.hidden_size is not None
            and self.hidden_size % self.tp_size != 0
        ):
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by "
                f"tp_size={self.tp_size} for fully-sharded MoE LoRA."
            )

    @property
    def requires_rank_local_materialization(self) -> bool:
        local_expert_ids = self.local_expert_ids
        assert local_expert_ids is not None
        return (
            self.ep_size > 1
            or self.tp_size > 1
            or len(local_expert_ids) != self.global_num_experts
            or any(
                expert_id != local_slot
                for local_slot, expert_id in enumerate(local_expert_ids)
            )
        )


_EXPERT_PROJECTIONS = frozenset(("gate_proj", "up_proj", "down_proj"))
_LORA_FACTORS = frozenset(("lora_A", "lora_B"))


def _parse_2d_expert_key(
    raw_name: str, spec: MoEEPLoadSpec
) -> tuple[int, str, str] | None:
    """Parse one numeric-expert PEFT key without confusing 3D MoE layouts."""
    parts = raw_name.split(".")
    expert_positions = [i for i, part in enumerate(parts) if part == "experts"]
    if not expert_positions:
        return None
    if len(expert_positions) != 1:
        raise ValueError(
            f"Ambiguous 2D MoE LoRA key {raw_name!r}: expected exactly one "
            "'experts' path component."
        )

    expert_pos = expert_positions[0]
    if expert_pos + 1 >= len(parts):
        return None
    expert_str = parts[expert_pos + 1]
    if not expert_str.isdigit():
        # Fused 3D and shared-outer layouts intentionally have no numeric
        # expert component. A projection after an intervening component,
        # however, is a malformed numeric-expert key rather than a 3D key.
        if (
            expert_pos + 4 < len(parts)
            and parts[expert_pos + 2] in _EXPERT_PROJECTIONS
            and parts[expert_pos + 3] in _LORA_FACTORS
            and parts[expert_pos + 4] == "weight"
        ):
            raise ValueError(
                f"Malformed 2D MoE LoRA key {raw_name!r}: expert index "
                f"{expert_str!r} is not a non-negative integer."
            )
        return None

    if (
        expert_pos + 5 != len(parts)
        or parts[expert_pos + 2] not in _EXPERT_PROJECTIONS
        or parts[expert_pos + 3] not in _LORA_FACTORS
        or parts[expert_pos + 4] != "weight"
    ):
        raise ValueError(
            f"Malformed 2D MoE LoRA key {raw_name!r}: expected "
            "'experts.<index>.(gate_proj|up_proj|down_proj)."
            "lora_(A|B).weight'."
        )

    expert_idx = int(expert_str)
    if expert_idx >= spec.global_num_experts:
        raise ValueError(
            f"MoE LoRA key {raw_name!r} has expert index {expert_idx}, but "
            f"the model has {spec.global_num_experts} routed experts."
        )
    projection = parts[expert_pos + 2]
    factor = parts[expert_pos + 3][-1]
    return expert_idx, projection, factor


def _load_tp_sharded_expert_tensor(
    safetensors_file,
    raw_name: str,
    projection: str,
    factor: str,
    lora_rank: int,
    spec: MoEEPLoadSpec,
) -> torch.Tensor:
    """Materialize only this TP rank's slice of one 2D expert factor."""
    tensor_slice = safetensors_file.get_slice(raw_name)
    shape = tuple(tensor_slice.get_shape())
    if len(shape) != 2:
        raise ValueError(
            f"2D MoE LoRA tensor {raw_name!r} must have two dimensions, "
            f"got shape {shape}."
        )
    if lora_rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {lora_rank}.")

    hidden_size = spec.hidden_size
    intermediate_size = spec.intermediate_size_per_partition
    if hidden_size is None or intermediate_size is None:
        raise ValueError(
            "TP-aware MoE loading requires projection dimensions from the "
            "resident FusedMoEWithLoRA module."
        )
    global_intermediate_size = intermediate_size * spec.tp_size

    shard_dim: int | None
    if projection in ("gate_proj", "up_proj"):
        if factor == "A":
            expected_shape = (lora_rank, hidden_size)
            shard_dim = 0 if spec.fully_sharded else None
        else:
            expected_shape = (global_intermediate_size, lora_rank)
            shard_dim = 0
    else:
        if factor == "A":
            expected_shape = (lora_rank, global_intermediate_size)
            shard_dim = 1
        else:
            expected_shape = (hidden_size, lora_rank)
            shard_dim = 0 if spec.fully_sharded else None

    if shard_dim is not None and shape[shard_dim] % spec.tp_size != 0:
        raise ValueError(
            f"Cannot TP-shard MoE LoRA tensor {raw_name!r} with shape {shape}: "
            f"dimension {shard_dim} is not divisible by tp_size={spec.tp_size}."
        )
    if shape != expected_shape:
        raise ValueError(
            f"MoE LoRA tensor {raw_name!r} has shape {shape}; expected "
            f"{expected_shape} for {projection} LoRA-{factor}."
        )
    if shard_dim is None or spec.tp_size == 1:
        return safetensors_file.get_tensor(raw_name)

    shard_size = shape[shard_dim] // spec.tp_size
    shard_start = spec.tp_rank * shard_size
    shard_end = shard_start + shard_size
    if shard_dim == 0:
        return tensor_slice[shard_start:shard_end, :]
    return tensor_slice[:, shard_start:shard_end]


class LoRAModel:
    """A LoRA fine-tuned model."""

    def __init__(
        self,
        lora_model_id: int,
        rank: int,
        loras: dict[str, LoRALayerWeights],
        is_3d_lora_weight: bool = False,
    ) -> None:
        """
        Args:
            lora_model_id: The integer id for the lora model.
            rank: lora rank.
            loras: module name -> weights for lora-replaced layers.
            is_3d_lora_weight: Whether the on-disk MoE adapter is in the 3D
                fused (gate_up_proj / down_proj) layout. Propagated from the
                originating LoRARequest. Only consulted by the LoRA model
                manager when enable_mixed_moe_lora_format is on.

        """
        self.id = lora_model_id

        assert lora_model_id > 0, (
            f"a valid lora id should be greater than 0, got {self.id}"
        )
        self.rank = rank
        self.loras: dict[str, LoRALayerWeights] = loras
        self.is_3d_lora_weight = is_3d_lora_weight

    def clone(self, lora_model_id: int) -> "LoRAModel":
        """Return a copy of the object with different ids.

        Will share the underlying tensors."""
        return self.__class__(
            lora_model_id,
            rank=self.rank,
            loras=self.loras.copy(),
            is_3d_lora_weight=self.is_3d_lora_weight,
        )

    def get_lora(self, module_name: str) -> LoRALayerWeights | None:
        """Get LoRA for a given module by name"""
        return self.loras.get(module_name, None)

    def check_lora_name(self, lora_name: str) -> bool:
        return lora_name in self.loras

    @staticmethod
    def _should_skip_module(module_name: str, skip_prefixes: list[str]) -> bool:
        """Check if a module should be skipped based on skip prefixes"""
        for prefix in skip_prefixes:
            if f".{prefix}" in module_name or module_name.startswith(prefix):
                return True
        return False

    @classmethod
    def from_lora_tensors(
        cls,
        lora_model_id: int,
        tensors: dict[str, torch.Tensor],
        peft_helper: PEFTHelper,
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        model_vocab_size: int | None = None,
        weights_mapper: WeightsMapper | None = None,
        skip_prefixes: list[str] | None = None,
    ) -> "LoRAModel":
        """Create a LoRAModel from a dictionary of tensors."""
        pin_memory = str(device) == "cpu" and PIN_MEMORY
        loras: dict[str, LoRALayerWeights] = {}
        for tensor_name, tensor in tensors.items():
            if is_base_embedding_weights(tensor_name):
                continue
            # Skip modules based on model-defined prefixes (e.g., MTP layers)
            if skip_prefixes and cls._should_skip_module(tensor_name, skip_prefixes):
                continue
            module_name, is_lora_a = parse_fine_tuned_lora_name(
                tensor_name, weights_mapper
            )
            if module_name not in loras:
                loras[module_name] = LoRALayerWeights.from_config(
                    module_name, peft_helper
                )

            if is_lora_a:
                if (
                    "lora_embedding_A" in tensor_name
                    and model_vocab_size is not None
                    and model_vocab_size != tensor.shape[1]
                ):
                    raise RuntimeError(
                        f"The embedding LoRA size({tensor.shape[1]}) must be consistent"
                        f" with the base model's vocabulary size({model_vocab_size})."
                    )
                loras[module_name].lora_a = tensor.to(device=device, dtype=dtype)
                if pin_memory:
                    loras[module_name].lora_a = loras[module_name].lora_a.pin_memory()
            else:
                loras[module_name].lora_b = tensor.to(device=device, dtype=dtype)

                if pin_memory:
                    loras[module_name].lora_b = loras[module_name].lora_b.pin_memory()

        return cls(lora_model_id, peft_helper.r, loras)

    @classmethod
    def from_local_checkpoint(
        cls,
        lora_dir: str,
        expected_lora_modules: set[str],
        peft_helper: PEFTHelper,
        *,
        lora_model_id: int | None = None,
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        model_vocab_size: int | None = None,
        weights_mapper: WeightsMapper | None = None,
        tensorizer_config_dict: dict | None = None,
        skip_prefixes: list[str] | None = None,
        moe_ep_spec: MoEEPLoadSpec | None = None,
    ) -> "LoRAModel":
        """Create a LoRAModel from a local checkpoint.

        Args:
            lora_dir: The local path that has lora data.
            expected_lora_modules: Name of modules that are expected to be
                replaced by lora.
            peft_helper: Loaded lora configuration information.
            lora_model_id: LoRA model id. If not given, automatically set by
                a global counter.
            device: Device where the lora model is loaded.
            dtype: dtype of the lora model weights.
            skip_prefixes: List of module name prefixes to skip during loading.
                Models can define this to skip modules not used in inference
                (e.g., MTP layers). Format: ["mtp."]
            moe_ep_spec: Per-rank 2D FusedMoE loading metadata sourced from
                the resident wrapper. Non-local EP experts are skipped, and
                safetensors projection factors are materialized directly as
                their rank-owned TP slices.

        Returns:
            Loaded LoRA Model.
        """
        lora_tensor_path = os.path.join(lora_dir, "adapter_model.safetensors")
        lora_bin_file_path = os.path.join(lora_dir, "adapter_model.bin")
        lora_pt_file_path = os.path.join(lora_dir, "adapter_model.pt")

        tensors: dict[str, torch.Tensor] = {}
        unexpected_modules: list[list[str] | str] = []

        def check_unexpected_modules(modules: dict):
            for lora_module in modules.keys():  # noqa
                if is_base_embedding_weights(lora_module):
                    continue
                # Handle PEFT file format where experts.base_layer is the
                # gate_up_proj and experts is the down_proj
                if "base_layer" in lora_module:
                    continue
                # Skip modules based on model-defined prefixes
                if skip_prefixes and cls._should_skip_module(
                    lora_module, skip_prefixes
                ):
                    continue
                module_name, _ = parse_fine_tuned_lora_name(lora_module, weights_mapper)
                # Case for expert lora weights
                if ".experts" in module_name:
                    expert_idx = module_name.find(".experts")
                    expert_suffix = module_name[expert_idx + 1 :]
                    if expert_suffix not in expected_lora_modules:
                        unexpected_modules.append(module_name)

                elif module_name.rsplit(".", 1)[-1] not in expected_lora_modules:
                    unexpected_modules.append(module_name)

            if unexpected_modules:
                raise ValueError(
                    f"While loading {lora_dir}, expected"
                    f" target modules in {expected_lora_modules}"
                    f" but received {unexpected_modules}."
                    f" Please verify that the loaded LoRA module is correct"
                )

        if tensorizer_config_dict:
            if (
                moe_ep_spec is not None
                and moe_ep_spec.requires_rank_local_materialization
            ):
                raise ValueError(
                    "Rank-local TP/EP MoE LoRA materialization requires "
                    "adapter_model.safetensors; tensorizer adapters are unsupported."
                )
            from tensorizer import TensorDeserializer

            tensorizer_config = TensorizerConfig(**tensorizer_config_dict)
            tensorizer_dir = tensorizer_config.tensorizer_dir
            if tensorizer_dir is None:
                raise ValueError("tensorizer_dir must be set in tensorizer config.")
            lora_tensor_path = os.path.join(tensorizer_dir, "adapter_model.tensors")
            tensorizer_args = tensorizer_config._construct_tensorizer_args()
            tensors = TensorDeserializer(
                lora_tensor_path,
                dtype=tensorizer_config.dtype,
                device=device,
                **tensorizer_args.deserialization_kwargs,
            )
            check_unexpected_modules(tensors)

        elif os.path.isfile(lora_tensor_path):
            # Find unexpected modules.
            # Use safetensor key as a source of truth to find expected modules.
            # in peft if you have target_modules A, B, C and C does not exist
            # in the model it won’t error and model will be trained with A, B
            # loraified. C won’t exist in the safetensor but it will exist in
            # the target_modules of the adapter_config.json.
            unexpected_modules = []
            with safetensors.safe_open(lora_tensor_path, framework="pt") as f:  # type: ignore
                # Load tensors if there are only expected modules.
                check_unexpected_modules(f)
                for module in f.keys():  # noqa
                    if moe_ep_spec is not None:
                        expert_key = _parse_2d_expert_key(module, moe_ep_spec)
                        if expert_key is not None:
                            expert_idx, projection, factor = expert_key
                            if expert_idx not in moe_ep_spec._local_expert_id_set:
                                continue
                            if moe_ep_spec.tp_size > 1:
                                tensors[module] = _load_tp_sharded_expert_tensor(
                                    f,
                                    module,
                                    projection,
                                    factor,
                                    peft_helper.r,
                                    moe_ep_spec,
                                )
                                continue
                    tensors[module] = f.get_tensor(module)
        elif os.path.isfile(lora_bin_file_path) or os.path.isfile(lora_pt_file_path):
            lora_file_path = (
                lora_bin_file_path
                if os.path.isfile(lora_bin_file_path)
                else lora_pt_file_path
            )
            if (
                moe_ep_spec is not None
                and moe_ep_spec.requires_rank_local_materialization
            ):
                raise ValueError(
                    "Rank-local TP/EP MoE LoRA materialization requires "
                    "adapter_model.safetensors; .bin/.pt adapters are unsupported."
                )
            tensors = torch.load(lora_file_path, map_location=device, weights_only=True)
            check_unexpected_modules(tensors)
        else:
            raise ValueError(f"{lora_dir} doesn't contain tensors")

        return cls.from_lora_tensors(
            lora_model_id=get_lora_id() if lora_model_id is None else lora_model_id,
            tensors=tensors,
            peft_helper=peft_helper,
            device=device,
            dtype=dtype,
            model_vocab_size=model_vocab_size,
            weights_mapper=weights_mapper,
            skip_prefixes=skip_prefixes,
        )
