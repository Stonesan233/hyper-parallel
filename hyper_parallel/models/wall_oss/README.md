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
  or install wall_x; the provider adds it to `sys.path`. Apply the latest
  `wall-oss-0.5-npu.patch` first: the results below use the vision fused
  attention plus fused SwiGLU/RMSNorm, float32 ArgSort and CPU-side vision
  window index.
- Install Hyper-Parallel with `pip install -e . --no-deps`; the run also needs
  `torchdata`, `ftfy`, `pybind11`, `omegaconf` (the offline dataset builder
  JIT-compiles a pybind11 helper).
- `compile.enabled` stays false in the recipe: this CANN 9.2.5 image has no
  triton-ascend, so both the default NPU Inductor and DVM backends fail.

## Prepare checkpoint and run

```bash
# One-time: pad the released vision MLP to the model's GEMM alignment.
python -m hyper_parallel.models.wall_oss.scripts.pad_checkpoint \
  /workspace/weights/model.safetensors /output_mem/weights_hp/model.safetensors

# 8-step smoke (16 processes). For the 16-episode probe set
# data.lerobot_config.episodes to 0-15 in the run config; the 600-episode
# config also runs but spends longer building the dataset.
TRAIN_CONFIG=hyper_parallel/models/wall_oss/recipes/train.yaml \
  bash hyper_parallel/models/wall_oss/recipes/run.sh --training.train_iters=8

# 500-step run: set WALL-OSS train config episodes=0-599 and
# hyperparams.scheduler.num_training_steps=500; the recipe is configured for 500.
bash hyper_parallel/models/wall_oss/recipes/run.sh
```

The run-specific WALL-OSS YAML is `/workspace/wall_oss_train.yaml` (the
micro batch 16 (recipe default since 2026-12-23), 600-episode config for the 500-step run).

## Results (A3-004, 16 dies)

> These results use the current wall-x NPU patch (vision `npu_fusion_attention`
> TND, fused SwiGLU/RMSNorm, float32 ArgSort for MoE routing and vision window
> inverse, CPU-side vision window index). The Hyper-Parallel recipe itself is
> unchanged.

8-step smoke, 16 episodes, driver 26.1.3, `model_init_dtype=float32`:

| step | step_time (s) | loss | max allocated (GB) |
| ---: | ---: | ---: | ---: |
| 1 | 12.07 | 0.2851 | 24.56 |
| 2 | 2.50 | 0.2189 | 26.58 |
| 3 | 2.41 | 0.2226 | 26.58 |
| 4 | 2.39 | 0.1798 | 26.58 |
| 5 | 2.36 | 0.1514 | 26.58 |
| 6 | 2.32 | 0.1537 | 26.58 |
| 7 | 2.27 | 0.1701 | 26.58 |
| 8 | 2.29 | 0.1467 | 26.58 |

Steady state (last 4 steps) averages **2.31 s/step**, **MFU 13.70%** using the
model's 111.893 TFLOPs/die estimate and the A3 dense BF16 Cube peak
353.8944 TFLOPS/die; **110.91 samples/s**. Max allocated HBM is 26.58 GB.

This is ~11.8% higher MFU than the wall-oss FSDP2 port with the same final
wall-x optimizations (4/4/4, 8-step MFU 12.25%, step 2.58 s, HBM ~34 GB), with
lower HBM due to the framework's FSDP sharding/prefetch/reshard layout. The
earlier pre-fusion 8-step/500-step measurements (5.82%/5.83%) are superseded.

### 500-step run

16 dies, 4/4/4, global batch 256, LIBERO episodes 0-599 (600 episodes),
`train_iters=500`, `lr_scheduler_iters=500`, `lr` cosine 5e-5 -> 1e-6,
`checkpoint.save_ckpt=false`:

- Completed all 500 optimizer steps. The framework's cyclic sampler cycles the
  1855 micro-batches from 600 episodes; the base wall-x trainer would need 700
  episodes for a one-epoch 500-step run.
- Final loss `0.0236181`; first-20 mean `0.15734877`; last-50 mean `0.02282978`;
  last-20 mean `0.0220715`; no NaN.
- Mean `performance/step_time` over steps 100-500: **2.2615 s**;
  **MFU 13.98%**; **113.20 samples/s**.
- Max allocated HBM 26.59 GB; max reserved 28.53 GB.
- Loss window means: steps 1-99 `0.07805`, 100-299 `0.03943`, 300-500 `0.02638`.

The 500-step log is in the migration evidence directory
(`hp_wallx_p1_500step/hp_500_wallx_p1.log`). Checkpoint saving is disabled in the
recipe; set `checkpoint.save_ckpt: true` if a resumable checkpoint is needed.

### 16/1/4 update (2026-12-23, recipe default)

Re-profile of the optimized wall-x path showed the base trainer was host-dispatch
bound (~42% device busy, ~15.8k kernels <20us per micro-iter). The same lever
applies here: `micro_batch_size: 16` with accumulation 1 (global batch still 256)
spreads fixed dispatch overhead over 4x more work per kernel. The recipe now
defaults to 16/1/4.

500-step run (600 episodes cyclic, steps 100-500, `num_workers=4`):

- Mean `performance/step_time` **1.8275 s**; **MFU 17.30%**; **140.08 samples/s**;
  final loss `0.0228`; max allocated 42.38 GB (max reserved 51.17 GB); no NaN.
- Distribution is uneven: from step 41 onward every 4th step shows a ~4.2 s
  data-side stall (108 occurrences). Excluding those, clean steps average
  **1.263 s** -> **MFU 25.02%** / 202.6 samples/s.
- Root cause of the stalls: worker starvation. Raising the recipe's
  `loader_options` to `num_workers: 12, prefetch_factor: 4` (the knob that
  actually feeds HP's FixedBatchDataLoader - the wall-x yaml `num_workers`
  is NOT used by the HP path) removes the periodic 4.2 s stalls.
- Re-run 500-step with `num_workers 12 / prefetch 4`: **MFU 18.68%, 151.24
  samples/s, 1.6927 s/step** (steps 100-500, spikes 108 -> 3), final
  last-20 mean loss 0.02348, no NaN. The recipe now defaults to
  `num_workers: 12, prefetch_factor: 4`.
- Correction: the earlier "clean-step MFU 25.02%" (1.263 s steps) was a
  prefetch-buffer artifact - those steps were served from pre-decoded
  buffers. The sustained data path carries a ~0.4 s/step serialized
  component that is insensitive to worker count (4->12) and to `pin_memory`;
  suspected per-batch single-worker build with AV1 video decode
  (~112 ms/sample) or main-process collation. HP-side future work.
- `pin_memory: false` measured 17.80% vs 17.52% on 120 iters - within noise;
  kept `true`.
- The 4/4/4 rows above (13.70% / 13.98%) are kept as history.
- Raw 500-step log archived as `hp_wallx_16p1/hp_500_16p1_nw12.log`, parsed
  summaries and the A/B logs in the same evidence directory.

### torch.compile toolchain check (2026-12-23)

`triton-ascend 3.6.0.post3` was installed (wheel transferred manually; the
container network cannot pull 352 MB). The small-MLP `torch.compile` probe
now **passes** on this torch_npu/CANN combination (previously
`Device npu not supported` / `TritonMissing`). Wiring compile into the model
still fails: dynamo crashes tracing the P1 `torch_npu.npu_swiglu` call
(`TypeError: '>=' not supported between NoneType and tuple`). Registering
the torch_npu fused ops as `torch.library` custom ops is the prerequisite
before any model-level compile; left as future work.

## Comparison with the wall-x base trainer

The wall-x base trainer (16/1/4 + `WALLX_FSDP_GROUP=6` unit grouping)
now reaches **500-step MFU 23.77% / 1.330 s** on the same hardware,
ahead of this integration's 18.68% / 1.6927 s. Two structural reasons:

- The wall-x patch's FSDP unit grouping does not apply here: this
  integration declares its own wrap units via `fsdp_wrap_modules`
  (per decoder layer / vision block / action leaf) and never calls
  wall-x `convert_to_fsdp`. Porting the LayerGroup grouping to the
  adapter is HP-side work.
- The data path carries a ~0.4 s/step serialized component (insensitive
  to worker count and pin_memory) that the base trainer does not have.

## wall_oss-perf: FSDP unit grouping port (null result)

This branch carries the experimental port of the wall-x base trainer's
LayerGroup unit grouping plus per-step data-wait instrumentation:

- `WALL_OSS_FSDP_GROUP=N` (default off): rebuilds decoder-layer /
  vision-block lists as LayerGroups of N in `build_model`; the framework's
  FSDP discovery then wraps whole groups (verified: 19 child units vs ~75,
  `Applied FSDP2 to 19 child units`). Loading requires a key-regrouped
  checkpoint: `python -m hyper_parallel.models.wall_oss.scripts.regroup_checkpoint`
  (824/1061 keys move; validated by load report + healthy loss curve).
- **Measured result: no gain.** 500-step MFU 18.65% / 1.6954 s vs 18.68% /
  1.6927 s ungrouped (statistically identical). Conclusion: the HP path's
  step time is not bound by per-unit collective count the way the wall-x
  base trainer was (its +2.2% there). The measured HP step composition:
  ~0.18 s data wait (torchdata iterator round-trip; insensitive to
  num_workers 4->12, pin_memory, and use_background_prefetcher) + ~0.35 s
  other framework overhead vs the base trainer.
- `[data-wait]` instrumentation in `WallOSSBatch.__call__` logs the
  per-step loader wait (mean ~0.18 s over 120/500-step runs).

### Data-wait diagnosis summary (wall_oss-perf)

Measured per-step loader wait: **~0.18 s** (instrumented in
`WallOSSBatch.__call__`). Ruled out by direct experiment: decode cost
(70 ms/item, random-episode == sequential), worker count (4 vs 12),
`use_background_prefetcher`, sampler generator vs materialized list,
`/dev/shm` capacity (1 TB). `pin_memory: false` recovers ~1.6%
(recipe now defaults to false). The remaining wait sits inside the
torch/torchdata multiprocess loader scheduling for this
video-batch workload; the instrumentation plus exclusion matrix is
packaged as issue material for the framework owners.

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
