# Copyright 2026 Huawei Technologies Co., Ltd
"""LeRobot preprocessing for WALL-OSS under Hyper-Parallel's sampler."""
from __future__ import annotations

from typing import Any

from torch.utils.data import Dataset

from hyper_parallel.data.batching import FixedBatchDataLoader
from hyper_parallel.data.dit import DiTBatch

from .assets import build_dataset_bundle, load_assets


class WallOSSDataset(Dataset):
    """Expose wall-x's PreprocessedDataset and DataCollator to Hyper-Parallel.

    The wall-x backend builds a global dataset and its native DataCollator when
    called with rank=0/world_size=1. Hyper-Parallel's FixedBatchDataLoader owns
    the rank sampler and checkpoint cursor; this wrapper therefore only proxies
    the dataset and the native collator.
    """
    def __init__(self, train_config_path: str, data_config: dict | None = None,
                 loader_options: dict | None = None, **runtime_kwargs: Any) -> None:
        del data_config, runtime_kwargs
        self.loader_options = dict(loader_options or {})
        unknown = self.loader_options.keys() - {"num_workers", "pin_memory", "prefetch_factor"}
        if unknown:
            raise ValueError(f"Unsupported WALL-OSS loader options: {sorted(unknown)}")
        self.assets = load_assets(train_config_path)
        self.dataset, self.collate_fn, self.train_iters = build_dataset_bundle(self.assets)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[index]

    def collate(self, samples: list[Any]) -> dict[str, Any]:
        # DiTTrainer's list-field unwrapping assumes one sample per field.
        # Wrapping the native batch under `data` preserves the real per-sample
        # lists and lets the WallOSSForActionTraining wrapper unpack them.
        batch = self.collate_fn(samples)
        # The native wall-x DataCollator returns a transformers BatchFeature
        # (a UserDict, not a dict). Hyper-Parallel's recursive device mover and
        # the wrapper only recurse into dict/list/tuple, so normalize it here.
        if not isinstance(batch, dict) and hasattr(batch, "data"):
            batch = dict(batch.data)
        elif not isinstance(batch, dict):
            batch = dict(batch)
        return {"data": batch}


class WallOSSCollator:
    """Bind the native wall-x DataCollator after the dataset is built."""
    def bind(self, dataset: WallOSSDataset) -> Any:
        if not isinstance(dataset, WallOSSDataset):
            raise TypeError("WallOSSCollator requires WallOSSDataset")
        return dataset.collate


def build_dataloader(dataset: WallOSSDataset, collate_fn: WallOSSCollator,
                     batch_sampler: Any = None, batch_size: int = 1, sampler_type: str = "cyclic",
                     seed: int = 42, num_workers: int = 0, pin_memory: bool = False,
                     drop_last: bool = True, prefetch_factor: int | None = None,
                     **runtime_kwargs: Any) -> FixedBatchDataLoader:
    """Use Hyper-Parallel's sampler and the native WALL-OSS collator."""
    del runtime_kwargs
    options = {"num_workers": num_workers, "pin_memory": pin_memory,
               "prefetch_factor": prefetch_factor}
    options.update(dataset.loader_options)
    return FixedBatchDataLoader(
        dataset, batch_sampler=batch_sampler, collate_fn=collate_fn.bind(dataset),
        batch_size=batch_size, sampler_type=sampler_type, seed=seed,
        drop_last=drop_last, **options,
    )


class WallOSSBatch(DiTBatch):
    """Declare the offline LeRobot source type to the generic Trainer."""
    def __init__(self, mesh_context: Any, device: Any, source_type: str = "offline",
                 pp_shared_data: bool = False) -> None:
        if source_type != "offline":
            raise ValueError("WALL-OSS LeRobot is an offline mapping source")
        super().__init__(mesh_context, device, pp_shared_data)
        import time as _time

        self._t = _time
        self._wait_total = 0.0
        self._wait_max = 0.0
        self._wait_n = 0

    def __call__(self, data_iterator: Any) -> dict[str, Any]:
        t0 = self._t.perf_counter()
        batch = next(data_iterator)
        dt = self._t.perf_counter() - t0
        self._wait_total += dt
        self._wait_max = max(self._wait_max, dt)
        self._wait_n += 1
        if self._wait_n % 20 == 0:
            import logging

            logging.getLogger(__name__).info(
                "[data-wait] n=%d mean=%.3fs max=%.3fs",
                self._wait_n,
                self._wait_total / self._wait_n,
                self._wait_max,
            )
        return batch
