# WALL-OSS-0.5 on Hyper-Parallel

This branch (`wall_oss`, based on PR #1975 `support wall_wm`) adds a
WALL-OSS-0.5 runner to Hyper-Parallel's generic `DiTTrainer` while reusing the
authoritative WALL-OSS implementation from X-Square-Robot/wall-x.

PR #1975 itself targets WALL-WM (Wan2.2 TI2V 5B DiT); it does not ship a
WALL-OSS adapter. This directory is the WALL-OSS adaptation.

## What was added

- `modeling_wall_oss.py`: `WallOSSForActionTraining(Qwen2_5_VLMoEForAction)`
  subclass (keeps the wall-x checkpoint FQNs unchanged) and a
  `forward(data, global_step)` wrapper for `DiTTrainer`.
- `adapter/provider.py`: `WallOSSModelProvider`, config/processor/vocab
  handling, and a `WallOSSAdapter` whose `model_class` is the Hyper-Parallel
  subclass.
- `adapter/data.py`: `WallOSSDataset` / `WallOSSCollator` / `build_dataloader`
  / `WallOSSBatch` using the wall-x LeRobot `PreprocessedDataset` and
  `DataCollator`; Hyper-Parallel owns the rank sampler.
- `adapter/fsdp.py`: FSDP units are vision blocks plus the parameter-bearing
  action-preprocessor leaves; language layers are left to the generic decoder
  discovery (declaring them twice causes an HSDPModule MRO conflict).
- `adapter/loss.py`: extracts the native scalar loss; only `flow_loss` /
  `cross_entropy_loss` remain diagnostics.
- `scripts/pad_checkpoint.py`: pads the released vision MLP (3420 -> 3456,
  `_GEMM_ALIGN=128`) to match the model's aligned shapes; the framework's
  distributed checkpoint loader cannot use wall_x's per-module
  `_load_from_state_dict` padding hook.
- `recipes/train.yaml`, `recipes/run.sh`.

Small generic hook in `models/_transformers/auto_model.py` and
`models/_transformers/model_builder.py`: providers may return
`checkpoint_initializers(model)` for parameters absent from the released
checkpoint (WALL-OSS-0.5 omits `action_preprocessor.propri_proj.weight`).

## Important WALL-OSS-specific handling

1. **Checkpoint conversion**: wall-x checkpoints use fused names
   (`model.layers...`, `visual...`). Transformers' qwen2_vl conversion mapping
   would rewrite them to `model.language_model...` / `model.visual...` and miss
   all weights. The provider keeps `model_type=qwen2_5_vl` during construction
   (wall_x attention checks it), then renames the root and vision configs to
   `wall_oss` after construction so `HuggingFaceCheckpointer` applies no
   conversion mapping.
2. **Vocabulary**: released `model.safetensors` has 155765 embedding rows while
   `config.json` says 151936 and the tokenizer is 151667. The provider reads
   the checkpoint row count with `safetensors` and sets `config.vocab_size`
   before construction; it does not call `Qwen2_5Adapter.load_weights` (which
   resizes to the tokenizer length).
3. **Task/config consistency**: the wall_x config builder reads
   `action_horizon_flow` and `use_state_string_representation` from the raw
   `data:` section while LeRobot reads them from `task:`. The provider forces
   the task values; the A3 run uses 10 and false.
4. **Processor sharing**: the provider builds the processor once and seeds
   `DataCollator._processor_cache` / `_action_tokenizer_cache`, so the model's
   `<|action|>/<|propri|>` token ids match the collator's input ids.
5. **Normalizers**: training-only forward does not need model-side Normalizer
   modules; skipping them avoids post-FSDP parameter injection. Checkpoint
   normalizer keys are treated as unexpected.
6. **FSDP precision**: top-level `model_init_dtype: float32` and
   `fsdp_config.mix_precision.custom_params` keep layernorms, `model.norm*`,
   and the action preprocessor in FP32 while the compute path is BF16.
7. **BatchFeature**: the native DataCollator returns a transformers
   `BatchFeature` (a UserDict). The dataset adapter converts it to a plain dict
   so Hyper-Parallel's recursive device mover and the wrapper can move nested
   tensors to NPU.

## Environment

- A3-004, 8 physical cards / 16 dies, CANN 9.2.5, driver 26.1.3,
  torch 2.10.0, torch_npu 2.10.0.post7.
- wall-x is not vendored. Set `WALL_X_PATH` (default `/workspace/repo/wall-x`)
  or install wall_x; the provider adds it to `sys.path`.
- Install Hyper-Parallel with `pip install -e . --no-deps`; the run also needs
  `torchdata`, `ftfy`, `pybind11`, `omegaconf` (the offline dataset builder
  JIT-compiles a pybind11 helper).

## Prepare checkpoint and run

```bash
# One-time: pad the released vision MLP to the model's GEMM alignment.
python -m hyper_parallel.models.wall_oss.scripts.pad_checkpoint \
  /workspace/weights/model.safetensors /output_mem/weights_hp/model.safetensors

# 8-step smoke (16 processes)
TRAIN_CONFIG=hyper_parallel/models/wall_oss/recipes/train.yaml \
  bash hyper_parallel/models/wall_oss/recipes/run.sh --training.train_iters=8

# 500-step run: set WALL-OSS train config episodes=0-599 and
# hyperparams.scheduler.num_training_steps=500; the recipe is configured for 500.
bash hyper_parallel/models/wall_oss/recipes/run.sh
```

The run-specific WALL-OSS YAML is `/workspace/wall_oss_train.yaml` (the
4/4/4, 600-episode config for the 500-step run).

## Results (A3-004, 4/4/4, 16 dies)

> Note: the 8-step/500-step numbers below were measured with the wall-x patch before the vision fused attention change. The same 4/4/4 8-step config with the new patch reaches **MFU 10.32%, FPS 83.81, StepTime 3.054s, final loss 0.167187**; the Hyper-Parallel 8/500-step runs should be re-run with the new wall-x patch.


8-step smoke, 16 episodes, driver 26.1.3, `model_init_dtype=float32`:

| step | step_time (s) | loss | max allocated (GB) |
| ---: | ---: | ---: | ---: |
| 1 | 16.45 | 0.3239 | 40.44 |
| 2 | 5.65 | 0.2175 | 42.41 |
| 3 | 5.43 | 0.2067 | 42.41 |
| 4 | 5.49 | 0.1569 | 42.41 |
| 5 | 5.41 | 0.1406 | 42.41 |
| 6 | 5.42 | 0.1559 | 42.41 |
| 7 | 5.46 | 0.1454 | 42.41 |
| 8 | 5.42 | 0.1708 | 42.41 |

Steady state (last 4 steps) averages **5.43 s/step**, **MFU ~5.82%** using the
model's 111.893 TFLOPs/die estimate and the A3 dense BF16 Cube peak
353.8944 TFLOPS/die; **~47.1 samples/s**.

This is ~10.8% higher MFU than the wall-oss FSDP2 Hyper-Parallel-style
port (4/4/4, MFU 5.26%, step 5.99 s, HBM ~50 GB), and uses less HBM because
the framework keeps weights in FP32 shards and uses its own prefetch/reshard
runtime.

### 500-step run

16 dies, 4/4/4, global batch 256, LIBERO episodes 0-599 (600 episodes),
`train_iters=500`, `lr_scheduler_iters=500`, `lr` cosine 5e-5 -> 1e-6,
`checkpoint.save_ckpt=false`:

- Completed all 500 optimizer steps.
- Final loss `0.0247862`; first-20 mean `0.172211`; last-50 mean `0.025343`;
  last-20 mean `0.023844`; no NaN.
- Mean `performance/step_time` over steps 100-500: **5.419 s**;
  **MFU 5.83%**; **47.24 samples/s**.
- Max allocated HBM 42.42 GB; max reserved 44.60 GB.
- Loss window means: steps 1-99 `0.0944`, 100-299 `0.0424`, 300-500 `0.0287`.

The 500-step log is in the migration evidence directory
(`hyper_parallel_wall_oss_500step.log`). Checkpoint saving is disabled in the
recipe; set `checkpoint.save_ckpt: true` if a resumable checkpoint is needed.

## Limitations

- The generic `DiTTrainer` still has no wall-oss-specific MFU logger; MFU is
  computed from the logged `performance/step_time`.
- Action-specific LR groups / `train_action_expert_only` are not wired; the
  run uses one AdamW group matching the 4/4/4 config.
- No TP/CP/PP/EP support; the provider rejects those axes.
- The checkpoint padding is a one-time asset conversion; reusing the original
  3420-width checkpoint requires calling the padding script.
- `comm_fusion` is off for the first validated run; `forward_prefetch_depth=2`
  and `reshard_after_forward/backward=false` are on.
