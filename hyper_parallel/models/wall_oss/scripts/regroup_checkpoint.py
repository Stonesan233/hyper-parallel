"""Regroup a WALL-OSS checkpoint's decoder/vision keys to match LayerGroups.

Companion to the provider's WALL_OSS_FSDP_GROUP regrouping: the model tree
rebuilds ``model.layers`` / ``visual.blocks`` as LayerGroup containers, so
checkpoint keys must move from

    model.layers.{i}.X        -> model.layers.{i // N}.layers.{i % N}.X
    visual.blocks.{i}.X       -> visual.blocks.{i // N}.blocks.{i % N}.X

Usage:
    python -m hyper_parallel.models.wall_oss.scripts.regroup_checkpoint \
        <in.safetensors> <out.safetensors> [group_n]
"""

from __future__ import annotations

import re
import sys

from safetensors.torch import load_file, save_file


def regroup_key(key: str, group_n: int) -> str:
    m = re.match(r"^(model\.layers)\.(\d+)\.(.*)$", key)
    if m:
        i = int(m.group(2))
        return f"{m.group(1)}.{i // group_n}.layers.{i % group_n}.{m.group(3)}"
    m = re.match(r"^(visual\.blocks)\.(\d+)\.(.*)$", key)
    if m:
        i = int(m.group(2))
        return f"{m.group(1)}.{i // group_n}.blocks.{i % group_n}.{m.group(3)}"
    return key


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    group_n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    state = load_file(src)
    out = {regroup_key(k, group_n): v for k, v in state.items()}
    moved = sum(1 for k in state if regroup_key(k, group_n) != k)
    save_file(out, dst)
    print(f"[regroup_checkpoint] {moved}/{len(state)} keys regrouped (N={group_n})")
    print(f"[regroup_checkpoint] wrote {dst}")


if __name__ == "__main__":
    main()
