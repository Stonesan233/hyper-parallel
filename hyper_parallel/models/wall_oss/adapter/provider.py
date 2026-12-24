# Copyright 2026 Huawei Technologies Co., Ltd
"""Construction and runtime-input provider for native WALL-OSS-0.5."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import logging
import math
import os
from typing import Any

import torch

from .assets import WallOSSAssets, ensure_wall_x_on_path, load_assets

ensure_wall_x_on_path()
from wall_x.model.qact.qwen2_5.adapter import Qwen2_5Adapter  # noqa: E402  pylint: disable=wrong-import-position

_LOGGER = logging.getLogger(__name__)
_ASSET_CACHE: dict[int, WallOSSAssets] = {}


class WallOSSAdapter(Qwen2_5Adapter):
    """Wall-x adapter variant whose model class is the Hyper-Parallel wrapper."""
    MODEL_TYPE = "qwen2_5"

    @classmethod
    def model_class(cls):
        from ..modeling_wall_oss import WallOSSForActionTraining  # pylint: disable=import-outside-toplevel
        return WallOSSForActionTraining


def _regroup_fsdp_units(model: Any, group_n: int) -> None:
    """Rebuild decoder-layer / vision-block lists as groups of ``group_n``.

    Each FSDP unit issues one reduce-scatter (+ all-gather back for the
    full-param optimizer) per step; on Ascend AICPU those collectives are
    launch-cost dominated, so coarse units cut the per-step collective
    count ~group_n x. The wall-x forward already dispatches through the
    LayerGroup containers (same code path as the base trainer's
    WALLX_FSDP_GROUP). Checkpoint keys are unaffected on the wall-x side;
    the loader mapping is validated by the load report / first-step loss.
    """
    import torch.nn as nn

    inner = getattr(model, "model", None)
    make_groups = getattr(model, "_make_text_layer_groups", None)
    if inner is not None and hasattr(inner, "layers") and callable(make_groups):
        n_units = make_groups(inner, group_n)
        _LOGGER.info("[wall_oss-perf] text layers regrouped: %d units", n_units)
    visual = getattr(model, "visual", None)
    if visual is not None and hasattr(visual, "blocks"):
        from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl import (
            Qwen2_5_VLVisionBlockGroup,
        )

        blocks = list(visual.blocks)
        fullatt = list(getattr(visual, "fullatt_block_indexes", []))
        groups = nn.ModuleList()
        for start in range(0, len(blocks), group_n):
            chunk = blocks[start : start + group_n]
            groups.append(
                Qwen2_5_VLVisionBlockGroup(
                    chunk,
                    list(range(start, start + len(chunk))),
                    fullatt,
                )
            )
        visual.blocks = groups
        _LOGGER.info(
            "[wall_oss-perf] vision blocks regrouped: %d units", len(groups)
        )


class WallOSSModelProvider:
    """Build the authoritative wall_x graph for Hyper-Parallel's DiTTrainer."""

    @staticmethod
    def prepare(distributed_setup: Any, *, peft_config: Any = None, **kwargs: Any) -> None:
        del kwargs
        if peft_config is not None:
            raise ValueError("WALL-OSS owns its native LoRA; set Trainer peft to null")
        mesh = getattr(distributed_setup, "mesh_context", None)
        if mesh is not None:
            unsupported = {
                axis: getattr(mesh, axis + "_size", 1)
                for axis in ("tp", "cp", "pp", "ep")
                if getattr(mesh, axis + "_size", 1) != 1
            }
            if unsupported:
                raise ValueError(
                    f"WALL-OSS currently validates DP/FSDP only: {unsupported}"
                )

    @staticmethod
    def resolve_pretrained(
        pretrained_model_name_or_path: str | None = None,
        *,
        train_config_path: str | None = None,
        attn_implementation: str | None = None,
        torch_dtype: Any = None,
        **kwargs: Any,
    ) -> tuple[Any, str]:
        """Return the wall-oss HF config and the local checkpoint path."""
        del kwargs
        config_file = train_config_path or os.environ.get("WALL_OSS_TRAIN_CONFIG")
        if not config_file:
            raise ValueError(
                "WALL-OSS requires train_config_path (or WALL_OSS_TRAIN_CONFIG)"
            )
        assets: WallOSSAssets = load_assets(str(config_file), logger=_LOGGER, adapter_cls=WallOSSAdapter)
        config = assets.model_config
        checkpoint = Path(
            str(pretrained_model_name_or_path)
            if pretrained_model_name_or_path
            else getattr(assets.cfg.checkpoint, "resume_from", "/workspace/weights/model.safetensors")
        )
        if checkpoint.is_dir():
            for candidate in ("model.safetensors", "pytorch_model.bin"):
                if (checkpoint / candidate).is_file():
                    checkpoint = checkpoint / candidate
                    break
        if not checkpoint.is_file():
            raise FileNotFoundError(f"WALL-OSS checkpoint not found: {checkpoint}")

        # The wall_x attention implementation requires model_type
        # "qwen2_5_vl" during construction. The rename that disables the
        # Transformers qwen2_vl conversion mapping is applied after the model
        # is built (in build_model), just before Hyper-Parallel's checkpoint
        # loader runs.
        config.architectures = ["WallOSSForActionTraining"]
        # The wall_x config builder reads these two fields from the raw `data:`
        # section while the LeRobot pipeline reads them from `task:`. Force the
        # authoritative task values to avoid a silent horizon/mask mismatch.
        task = assets.cfg.task
        config.action_horizon_flow = task.action_horizon_flow
        config.use_state_string_representation = task.use_state_string_representation
        config.dof_config = task.dof_config
        config.agent_pos_config = task.agent_pos_config
        if attn_implementation:
            config._attn_implementation = attn_implementation
        if torch_dtype is not None:
            config.torch_dtype = torch_dtype

        # The released WALL-OSS-0.5 checkpoint embedding has more rows than
        # config.json advertises. Hyper-Parallel has no auto-resize; set the
        # target shape from the checkpoint before construction.
        vocab_size = getattr(config, "vocab_size", None)
        try:
            from safetensors import safe_open  # pylint: disable=import-outside-toplevel
            with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
                keys = set(handle.keys())
                for key in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
                    if key in keys:
                        vocab_size = int(handle.get_slice(key).get_shape()[0])
                        break
        except Exception as exc:  # pragma: no cover - diagnostic safety net
            _LOGGER.warning("Could not inspect WALL-OSS checkpoint vocab: %s", exc)
        if vocab_size:
            config.vocab_size = int(vocab_size)
        _LOGGER.info("WALL-OSS checkpoint vocab_size=%s", config.vocab_size)

        key = id(assets)
        _ASSET_CACHE[key] = assets
        config._walloss_assets_id = key
        return config, str(checkpoint)

    @staticmethod
    def build_model(config: Any) -> Any:
        """Construct the model under the framework's meta-init context."""
        key = getattr(config, "_walloss_assets_id", None)
        assets = _ASSET_CACHE.pop(key, None)
        if assets is None:
            raise RuntimeError("WALL-OSS assets were not resolved before build_model")
        if hasattr(config, "_walloss_assets_id"):
            delattr(config, "_walloss_assets_id")
        model = assets.adapter.create_model(
            assets.processor, assets.tokenizer_mixin, config
        )
        # Disable Transformers' qwen2_vl conversion mapping (model... ->
        # model.language_model..., visual -> model.visual). The wall_x
        # checkpoint already uses the fused wall-oss layout. Both the root and
        # the nested vision config must be renamed because conversion mapping
        # is resolved recursively for every PreTrainedModel. This must happen
        # after construction because the wall_x attention checks model_type.
        config.model_type = "wall_oss"
        if getattr(config, "vision_config", None) is not None:
            config.vision_config.model_type = "wall_oss"
        # Do NOT call Qwen2_5Adapter.load_weights here: it resizes the token
        # embeddings to the processor length (which differs from the released
        # checkpoint) and installs inference-only normalizer modules. The
        # generic Hyper-Parallel checkpoint loader owns weights loading.
        group_n = int(os.environ.get("WALL_OSS_FSDP_GROUP", "0") or 0)
        if group_n > 1:
            _regroup_fsdp_units(model, group_n)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        from .registration import MODEL_ADAPTER_SPEC  # pylint: disable=import-outside-toplevel
        model._hp_model_adapter_spec = MODEL_ADAPTER_SPEC  # pylint: disable=protected-access
        return model

    build_from_config = build_model

    @staticmethod
    def prepare_training_inputs(micro_batch: dict, *, global_step: int) -> dict:
        """Pass the optimizer clock to the wrapped native training forward."""
        return {**micro_batch, "global_step": global_step}

    @staticmethod
    def checkpoint_initializers(model: Any) -> dict:
        """Initialize the wall-oss parameter absent from the released checkpoint.

        The released WALL-OSS-0.5 checkpoint omits
        `action_preprocessor.propri_proj.weight`; wall_x's loader leaves that
        parameter randomly initialized. Hyper-Parallel's strict loader requires
        every owned tensor to be loaded or explicitly initialized, so provide
        the same default nn.Linear kaiming-uniform initialization here.
        """
        initializers: dict[str, Any] = {}
        for name, module in model.named_modules():
            if name.endswith("action_preprocessor.propri_proj") and hasattr(module, "weight"):
                shape = tuple(module.weight.shape)

                def _factory(shape=shape) -> torch.Tensor:
                    weight = torch.empty(shape, dtype=torch.float32, device="cpu")
                    torch.nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
                    return weight

                initializers[f"{name}.weight"] = _factory
        _LOGGER.info("WALL-OSS checkpoint initializers: %s", sorted(initializers))
        return initializers
