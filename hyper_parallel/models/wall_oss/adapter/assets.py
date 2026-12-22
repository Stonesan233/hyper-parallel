# Copyright 2026 Huawei Technologies Co., Ltd
"""Shared WALL-OSS config/processor/normalizer asset loader.

WALL-OSS is implemented in the external `wall_x` package. This module keeps
the wall_x imports lazy so importing Hyper-Parallel never requires wall_x.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
from typing import Any

_LOGGER = logging.getLogger(__name__)


def ensure_wall_x_on_path() -> None:
    """Put a local wall-x checkout on sys.path when WALL_X_PATH is not set."""
    candidates = [
        os.environ.get("WALL_X_PATH"),
        "/workspace/repo/wall-x",
        str(Path(__file__).resolve().parents[5] / "wall-x"),
        str(Path(__file__).resolve().parents[5] / "wall-oss-0.5"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.insert(0, candidate)
            return


@dataclass
class WallOSSAssets:
    """Objects shared by the model provider and the dataset adapter."""
    cfg: Any
    adapter: Any
    processor: Any
    tokenizer_mixin: Any
    normalizer_action: Any
    normalizer_propri: Any
    model_config: Any
    train_iters: int = 0


def load_assets(train_config_path: str, *, logger: logging.Logger | None = None,
                adapter_cls: Any = None) -> WallOSSAssets:
    """Load the wall-x TrainConfig, processor, normalizers and model config."""
    ensure_wall_x_on_path()
    from wall_x.config.loader import load_config  # pylint: disable=import-outside-toplevel
    from wall_x.data.backends.lerobot.build import load_lerobot_normalizers  # pylint: disable=import-outside-toplevel
    from wall_x.model.qact.qwen2_5.adapter import Qwen2_5Adapter  # pylint: disable=import-outside-toplevel

    cfg = load_config(train_config_path)
    adapter = (adapter_cls or Qwen2_5Adapter)(cfg=cfg, logger=logger or _LOGGER)

    loaded = load_lerobot_normalizers(cfg)
    if loaded is None:
        raise ValueError(
            "WALL-OSS LeRobot run requires data.norm_stats_path and data.key_mappings "
            "so the action/proprioception normalizers can be built"
        )
    normalizer_action, normalizer_propri, _stats_path, _dataset_name = loaded
    adapter.normalizer_action = normalizer_action
    adapter.normalizer_propri = normalizer_propri

    processor_dict = adapter.load_processor(None)
    processor = processor_dict["processor"]
    tokenizer_mixin = processor_dict.get("tokenizer_mixin")
    model_config = adapter.build_model_config()
    # Keep the model and the LeRobot collator on one processor/tokenizer. The
    # collator's class caches are populated by this provider; otherwise the
    # data pipeline would build a second processor and could drift on the
    # <|action|>/<|propri|> token ids.
    from wall_x.data.backends.lerobot.loader import DataCollator  # pylint: disable=import-outside-toplevel
    DataCollator._processor_cache[getattr(cfg.model, "processor_path", "")] = processor  # pylint: disable=protected-access
    train_action_tokenizer = processor_dict.get("train_action_tokenizer")
    action_tokenizer_path = getattr(cfg.data, "action_tokenizer_path", None)
    if train_action_tokenizer is not None and action_tokenizer_path:
        DataCollator._action_tokenizer_cache[action_tokenizer_path] = train_action_tokenizer  # pylint: disable=protected-access
    padding_side = getattr(cfg.data, "padding_side", None)
    if padding_side:
        processor.tokenizer.padding_side = padding_side
    return WallOSSAssets(
        cfg=cfg,
        adapter=adapter,
        processor=processor,
        tokenizer_mixin=tokenizer_mixin,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        model_config=model_config,
    )


def build_dataset_bundle(assets: WallOSSAssets) -> tuple[Any, Any, int]:
    """Build the global (unsharded) LeRobot dataset and its DataCollator."""
    # VLAdapter.load_dataset returns (dataset_wrapper, native_loader, train_iters).
    _dataset_wrapper, train_loader, train_iters = assets.adapter.load_dataset(
        assets.cfg.data,
        assets.processor,
        0,
        1,
        tokenizer_mixin=assets.tokenizer_mixin,
        normalizer_action=assets.normalizer_action,
        normalizer_propri=assets.normalizer_propri,
        model_config=assets.model_config,
    )
    assets.train_iters = int(train_iters)
    return train_loader.dataset, train_loader.collate_fn, assets.train_iters
