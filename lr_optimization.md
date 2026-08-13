# Action expert data-loading optimization

## Goal

Reduce the long periods where the GPU is idle while CPU workers decode and preprocess a full
shard. The observed pattern was roughly 10 minutes of CPU work followed by about 10 seconds of
GPU work.

## Root cause

The previous pipeline had two compounding costs:

1. `ShardedMixtureDataset` waited for `get_shard()` to return a complete Python list before it
   yielded the first sample. With the default `shard_size=1024`, all 1,024 samples had to be
   decoded and processed before the DataLoader could form a batch.
2. `ShardedSingleStepDataset.shard_dataset()` split every episode into
   `1 / episode_sampling_rate` pieces. At the default rate of `0.1`, one episode was distributed
   across up to ten shards. Loading any one of those pieces calls `LeRobotEpisodeLoader.__getitem__`,
   which decodes every frame of all configured camera videos for the complete episode. The same
   videos could therefore be decoded again in later shards.

`episode_sampling_rate` did not actually discard 90% of the steps: it split all steps into ten
groups and retained every group.

## Implemented changes

### Incremental shard streaming

- Added `ShardedDataset.iter_shard()` with a backwards-compatible fallback to `get_shard()`.
- `ShardedSingleStepDataset.iter_shard()` now yields each processed timestep immediately.
- `get_shard()` remains available and materializes `list(iter_shard(...))` for compatibility.
- `ShardedMixtureDataset.__iter__()` consumes `iter_shard()` directly instead of waiting on a
  background future that builds a complete shard list.

Expected behavior:

```text
before: decode/process full shard -> first DataLoader batch -> GPU
after:  decode one episode -> process enough samples -> first DataLoader batch -> GPU
```

This removes the full-shard startup barrier and also prevents RAM consumption from growing with
the number of processed samples in a shard.

### Preserve episode locality

- Each episode is assigned to exactly one logical shard.
- Timestep order inside an episode is still seed-based and shuffled.
- Episodes are greedily assigned to the currently smallest shard to retain approximate balancing.
- The number of shards is capped at the number of episodes, because an episode cannot remain
  intact if there are more shards than episodes.

This makes a complete episode video decode reusable for all selected timesteps from that episode
instead of decoding the episode again for every split shard.

## Behavioral trade-offs

- A shard can exceed `shard_size` when one episode is longer than the target shard size. This no
  longer causes a correspondingly large processed list in memory because samples are streamed.
- Samples are grouped by episode within a shard. Episode and timestep orders remain shuffled, but
  the old global shuffle of an already-materialized shard was removed to preserve decode locality.
- The change removes duplicate decode caused by assigning one episode to multiple shards. It does
  not cache decoded video across epochs or repeated visits to the same shard.
- Random color jitter, crop, normalization, and state dropout remain online. They are not frozen
  into a preprocessed cache.

## Validation

Commands run:

```bash
uv run --with ruff ruff check --fix \
  gr00t/data/interfaces.py \
  gr00t/data/dataset/sharded_single_step_dataset.py \
  gr00t/data/dataset/sharded_mixture_dataset.py \
  tests/gr00t/data/test_sharded_datasets.py

uv run --with ruff ruff format \
  gr00t/data/interfaces.py \
  gr00t/data/dataset/sharded_single_step_dataset.py \
  gr00t/data/dataset/sharded_mixture_dataset.py \
  tests/gr00t/data/test_sharded_datasets.py

uv run --with pytest pytest \
  tests/gr00t/data/test_sharded_datasets.py \
  tests/gr00t/data/test_dataset_factory.py -q
```

Result: **15 tests passed**. Added coverage verifies that incremental iteration processes only one
sample before its first yield and that an episode never appears in multiple shards.

## Real-training verification

Run the existing command without changing its training configuration:

```bash
./train_action_expert.sh
```

Compare these metrics against the previous run:

- time from `Creating custom train dataloader` to the first training step;
- GPU utilization over at least 100 steps;
- `samples/sec` or `steps/sec` after warm-up;
- CPU utilization and storage read throughput;
- host RAM usage;
- loss curve for equivalent steps.

The old `Wait for shard ...` log disappears because training no longer blocks on full-shard
materialization. GPU utilization may still have short gaps while a worker decodes the next complete
episode. If decode remains slower than GPU consumption, the next optimization should be a persistent
raw-frame/episode cache, not a cache of augmented model-ready tensors.

## Recommended next phase if GPU starvation remains

Instrument these separately on the real dataset:

1. parquet loading time;
2. video decode time per camera and episode;
3. sample processor/augmentation time;
4. batch collator/Qwen processor time;
5. GPU training-step time.

If video decode dominates, build an episode-level decoded-image cache (LMDB, Zarr, or WebDataset)
while keeping random augmentation online. If processor time dominates, move image/state/action
processing into a vectorized batch collator. A processed-tensor shard cache is not recommended
because it fixes random augmentation and tightly couples cached data to the model processor config.
