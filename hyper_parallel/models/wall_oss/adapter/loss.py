# Copyright 2026 Huawei Technologies Co., Ltd
"""Model-owned loss extraction for WALL-OSS."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class WallOSSLoss(nn.Module):
    """Use the native differentiable loss; flow/CE values remain diagnostics."""
    def forward(self, model_output: Any, labels: Any = None) -> torch.Tensor:
        del labels
        loss = (
            model_output.get("loss")
            if isinstance(model_output, Mapping)
            else getattr(model_output, "loss", None)
        )
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("WALL-OSS model output must contain a scalar loss")
        return loss
