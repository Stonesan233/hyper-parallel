"""Pad the released WALL-OSS vision MLP to the model's GEMM alignment.

WALL-OSS uses `Qwen2_5_VLMLP._GEMM_ALIGN = 128` (3420 -> 3456) and pads the
checkpoint in its module-level `_load_from_state_dict`. Hyper-Parallel's
distributed checkpoint loader requires the on-disk tensors to already have the
model's aligned shape, so run this once on the released `model.safetensors`:
    python -m hyper_parallel.models.wall_oss.scripts.pad_checkpoint \
        /workspace/weights/model.safetensors /workspace/weights_hp/model.safetensors
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--original-intermediate-size", type=int, default=3420)
    parser.add_argument("--align", type=int, default=128)
    args = parser.parse_args()
    orig = args.original_intermediate_size
    padded = ((orig + args.align - 1) // args.align) * args.align
    pad = padded - orig
    state = load_file(args.src)
    gate_up = down = 0
    for key, weight in list(state.items()):
        if key.endswith(".mlp.gate_up_proj.weight") and weight.shape == (2 * orig, 1280):
            gate, up = weight.split([orig, orig], dim=0)
            state[key] = torch.cat([
                torch.nn.functional.pad(gate, (0, 0, 0, pad)),
                torch.nn.functional.pad(up, (0, 0, 0, pad)),
            ], dim=0)
            gate_up += 1
        elif key.endswith(".mlp.down_proj.weight") and weight.shape == (1280, orig):
            state[key] = torch.nn.functional.pad(weight, (0, pad))
            down += 1
        elif key.endswith(".mlp.gate_up_proj.bias") and weight.shape == (2 * orig,):
            gate, up = weight.split([orig, orig], dim=0)
            state[key] = torch.cat([
                torch.nn.functional.pad(gate, (0, pad)),
                torch.nn.functional.pad(up, (0, pad)),
            ], dim=0)
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(dst))
    print(f"padded {gate_up} gate_up and {down} down projections: {orig} -> {padded} -> {dst}")


if __name__ == "__main__":
    main()
