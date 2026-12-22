# Copyright 2026 Huawei Technologies Co., Ltd
"""FSDP execution units for Qwen2.5-VL + action expert."""
from __future__ import annotations

from typing import Any


def fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Declare the language decoder layers, vision blocks and action leaves."""
    # The language decoder layers are discovered by the generic HF decoder
    # discovery.  Declaring them again makes the FSDP adapter wrap the same
    # module twice (HSDPModule MRO conflict).  Only the vision/action branches
    # need explicit units because they are excluded from decoder discovery.
    units: list[str] = []
    visual = getattr(model, "visual", None)
    for index in range(len(getattr(visual, "blocks", ()))):
        units.append(f"visual.blocks.{index}")
    action = getattr(model, "action_preprocessor", None)
    if action is not None:
        for name, module in action.named_modules():
            if not name or any(True for _ in module.children()):
                continue
            if not any(True for _ in module.parameters(recurse=False)):
                # Buffers/no-parameter helpers (mse_loss, normalizer min/delta)
                # do not need their own FSDP wrapper.
                continue
            units.append(f"action_preprocessor.{name}")
    return tuple(units)


def fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """The vision and action branches are not HF decoder containers."""
    del model
    return ("visual", "action_preprocessor")


def fsdp_execution_order(model: Any, selected: Any) -> tuple[str, ...]:
    """First-forward order: vision encoder, action conditioning, LM blocks."""
    del model
    selected = set(selected)

    def _key(name: str) -> tuple[int, str]:
        if name == "visual" or name.startswith("visual."):
            return (0, name)
        if name == "action_preprocessor" or name.startswith("action_preprocessor."):
            return (1, name)
        if name == "model" or name.startswith("model."):
            return (2, name)
        return (3, name)

    return tuple(sorted(selected, key=_key))
