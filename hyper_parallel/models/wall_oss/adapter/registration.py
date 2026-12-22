# Copyright 2026 Huawei Technologies Co., Ltd
"""Lazy model discovery for WALL-OSS-0.5."""
from __future__ import annotations

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter

from .fsdp import fsdp_execution_order, fsdp_excluded_subtrees, fsdp_wrap_modules
from .provider import WallOSSModelProvider


register_custom_model(
    "WallOSSForActionTraining",
    "hyper_parallel/models/wall_oss/modeling_wall_oss",
    "WallOSSForActionTraining",
)
MODEL_ADAPTER_SPEC = ModelAdapterSpec(
    architecture="WallOSSForActionTraining",
    model_type="wall_oss",
    dit=lambda: WallOSSModelProvider,
    fsdp_wrap_modules=fsdp_wrap_modules,
    fsdp_excluded_subtrees=fsdp_excluded_subtrees,
    fsdp_execution_order=fsdp_execution_order,
)
register_model_adapter(MODEL_ADAPTER_SPEC)
