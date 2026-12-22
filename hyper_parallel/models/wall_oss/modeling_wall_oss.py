# Copyright 2026 Huawei Technologies Co., Ltd
"""Native WALL-OSS-0.5 model classes and DiTTrainer adapter output."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

import torch

from .adapter.assets import ensure_wall_x_on_path

ensure_wall_x_on_path()

from wall_x.model.qact.qwen2_5 import (  # noqa: E402  pylint: disable=wrong-import-position
    Qwen2_5_VLConfig,
    Qwen2_5_VLMoEForAction,
)


@dataclass
class WallOSSOutput:
    """Separate the differentiable objective from diagnostic loss values."""
    loss: torch.Tensor | None = None
    extra_metrics: dict[str, torch.Tensor] | None = None


class WallOSSForActionTraining(Qwen2_5_VLMoEForAction):
    """WALL-OSS model with Hyper-Parallel's (data, global_step) forward contract.

    Subclassing (instead of composing) keeps the released checkpoint's state
    dict FQNs unchanged. The native loss is computed by train_step_forward;
    Hyper-Parallel's DiTTrainer calls this wrapper and extracts `.loss`.
    """
    def __init__(self, config, processor=None, tokenizer_mixin=None, use_selective_recompute=False):
        super().__init__(config, processor, tokenizer_mixin, use_selective_recompute)
        self._hp_forward_signature = inspect.signature(self.forward)

    def forward(self, data: dict | None = None, global_step: int = 0):
        if data is None:
            raise ValueError("WALL-OSS forward expects a data dictionary")
        del global_step
        device = self.model.embed_tokens.weight.device

        def _move(value):
            if isinstance(value, torch.Tensor):
                return value.to(device, non_blocking=True)
            if isinstance(value, dict):
                return {key: _move(item) for key, item in value.items()}
            if isinstance(value, list):
                return [_move(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_move(item) for item in value)
            return value

        data = _move(data)
        output = self.train_step_forward(use_cache=False, **data)
        if output.loss is None:
            raise ValueError("WALL-OSS model did not return a differentiable loss")
        metrics: dict[str, Any] = {}
        for name in ("cross_entropy_loss", "flow_loss"):
            value = getattr(output, name, None)
            if isinstance(value, torch.Tensor):
                metrics[name] = value.detach()
        return WallOSSOutput(loss=output.loss, extra_metrics=metrics or None)


__all__ = ["Qwen2_5_VLConfig", "Qwen2_5_VLMoEForAction", "WallOSSForActionTraining", "WallOSSOutput"]
