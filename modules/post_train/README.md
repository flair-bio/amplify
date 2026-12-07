# Post-training with latent alignment

Teach AMPLIFY to capture structural information **from protein sequences alone**.
Training pairs sequences with precomputed per-residue structure embeddings or
computes frozen MiAE-L targets on demand from N/CA/C coordinates, updates the
pretrained sequence model, and exports a reusable AMPLIFY checkpoint.
The exported model needs neither structures nor structure embeddings at inference.

The method is called **`latent_alignment`** throughout the configuration and
method-specific code. It aligns continuous embedding vectors, not protein
coordinates. Structural alignment describes the broader goal; `latent_alignment`
identifies the method implemented here.

This module handles post-training, not structure acquisition or
benchmark-specific fine-tuning. Downstream evaluation remains in
[`modules/evaluate`](../evaluate).

## Quick start

Run from the repository root. You need a complete local native AMPLIFY
masked-language-model checkpoint, a prepared embedding dataset, and a
BF16-capable CUDA GPU.

```bash
uv run --extra post_train python -m modules.post_train.src.run_post_train \
  modules/post_train/configs/latent_alignment.yaml \
  student.checkpoint=/absolute/path/to/native-amplify \
  student.trust_remote_code=true \
  dataset.path=/absolute/path/to/miae-l-embeddings \
  output_dir=/absolute/path/to/new-run
```

Replace the paths before running. **Use a new output directory for each run.**
Checkpoint-owned Python is executed during loading; review it before enabling
`student.trust_remote_code`.

The runner uses the first visible CUDA GPU, respecting scheduler allocations and
`CUDA_VISIBLE_DEVICES`. It fails if no GPU is visible rather than silently using
CPU. Explicit overrides are available: `training.device=cuda:0`, or
`training.device=cpu` for small checks.

To compute targets from the validated backbone pool instead of precomputed
embeddings, set:

```bash
dataset.kind=backbone_pool \
dataset.path=/network/scratch/o/oseaj/amplify/post_train_data/upload_data/atlas_backbones \
teacher.checkpoint=/network/scratch/o/oseaj/amplify/post_train_data/checkpoints/miae-l \
training.max_steps=100
```

For a packaged backbone pool, `dataset.path` accepts the package directory,
`dataset.json`, or `backbones.sqlite`. The loader uses the manifest's relative
index, shard, and split-audit paths, and checks the completion records in the
stage audit. It does not consult the original work-directory path. The current
package is a symlink view; dereference its links when making a portable copy.
Packaged shards are checked by indexed size and sampled record contents, not
modification time, so copied packages remain usable.

The original work-directory layout is also supported and still requires
`backbone_index/complete.json`. Both layouts preserve the fixed validation split
and ignore excluded records.
Training trusts the packaged split assignments without runtime sequence
deduplication or train/validation overlap scanning. `teacher.checkpoint` points to the local
Hugging Face MiAE-L checkpoint. The MiAE encoder implementation is vendored
locally; this mode does not import `amplify-downstream-data-prep`.

### Use a pre-downloaded Hugging Face dataset

Download the dataset before launching training, keeping `dataset.json` and its
relative embedding paths together. Point `dataset.path` at the downloaded
directory, not the manifest file:

```bash
dataset.path=/absolute/path/to/miae-l-embeddings
```

Training finds `dataset.json` inside that directory without contacting the Hub.
Use an absolute path, `./...` or `~/...` to make local intent explicit; a missing
local path fails rather than falling back to a Hub download. Leave
`dataset.revision` unset for local data. For reproducibility, pin and record the
Hub commit when downloading.

### Alternatively, load directly from the Hub

The same setting also accepts a Hub dataset ID:

```yaml
dataset:
  path: flair-bio/miae-l-embeddings
```

An existing local directory takes precedence; otherwise, a Hub ID downloads or
reuses a cached snapshot. `dataset.revision` is optional: omit it for the default
branch, or specify a branch, tag or commit hash. A full commit hash is recommended
for reproducibility. The resolved snapshot commit is recorded in `run.json` even
when the requested revision is a branch or omitted.

Cache placement uses standard Hugging Face settings such as `HF_HOME` and
`HF_HUB_CACHE`; there is no dataset-specific cache setting. Authenticate separately
for private datasets. Inputs are read-only. For either source, the manifest
defaults to `dataset.json`; override `dataset.manifest_file` for a nested manifest.

## What training does

Each optimizer update combines two objectives:

1. **Masked language modeling (MLM):** predict selected residues from corrupted
   sequences using the pretrained MLM decoder. By default, 15% of residues are
   selected; of those, 80% become MASK, 10% become a uniformly sampled vocabulary
   token, and 10% remain unchanged.
2. **Latent alignment:** match each clean-sequence residue representation to its
   corresponding frozen structure target, loaded from embeddings or computed
   from coordinates by the frozen MiAE-L encoder. Separate trainable linear
   projections map both representations into a shared, L2-normalized space.
   Symmetric InfoNCE pulls matching pairs together and contrasts them against
   every other residue in the same protein pool, including same-protein residues.

```text
loss = mlm.loss_weight * MLM loss
     + alignment.loss_weight * latent alignment loss
```

The default MLM and alignment weights are `1.0` and `0.5`, respectively.
Sequence features are captured just before the encoder's final normalization.
The entire native sequence model, including its MLM decoder, is updated
alongside the new projections and temperature. Structure targets remain fixed.
The MiAE-L encoder is loaded once only in `backbone_pool` mode.

Precomputed-embedding training makes **one pass** over its training split by
default; the backbone-pool mode also makes one reproducibly shuffled pass by
default. Set `training.max_steps` for a bounded seeded experiment; batches are
unique internally, while a record may recur across updates. Both modes export
the final checkpoint.
There is no early stopping, checkpoint selection, learning-rate schedule or
optimizer resume.

## Configure a run

Edit [`configs/latent_alignment.yaml`](configs/latent_alignment.yaml), or append
`key=value` overrides to the command. YAML files merge left to right, followed by
terminal overrides. Relative paths resolve from your shell's working directory.

The supplied YAML uses:

| Setting | Value | Meaning |
| --- | --- | --- |
| `training.batch_size` | 256 | Proteins contributing to one optimizer update |
| `alignment.pool_proteins` | 256 | Proteins sharing contrastive negatives; one pool per update |
| `training.microbatch_size` | 32 | Proteins processed in each model forward |
| `training.anchor_chunk_size` | 1024 | Residue anchors processed per contrastive similarity block |
| `alignment.projection_dim` | 512 | Shared sequence/structure embedding dimension |
| `mlm.loss_weight` | 1.0 | MLM contribution to the total loss |
| `alignment.loss_weight` | 0.5 | Alignment contribution to the total loss |
| `training.encoder_lr` | `3e-6` | Learning rate for the pretrained encoder and MLM decoder |
| `training.head_lr` | `1e-3` | Learning rate for projections and temperature |
| `training.validation_interval` | 25 | Optimizer updates between diagnostic validations |
| `training.max_steps` | `null` | Optional update limit for seeded batch sampling |
| `training.sampling_policy` | `uniform_record` | `uniform_record` or `cluster_balanced` (requires `backbone_pool`, `max_steps`, and cluster sidecars) |
| `sampling_seed` | `null` | Optional seed for training batch sampling (defaults to `seed`) |
| `dataset.min_ptm` | `null` | Optional minimum training pTM in `[0, 1]` (`backbone_pool` only; recomputes eligible clusters) |
| `dataset.min_mean_plddt` | `null` | Optional minimum training mean pLDDT in `[0, 1]` (`backbone_pool` only; recomputes eligible clusters) |
| `dataset.kind` | `precomputed_embeddings` | Use existing targets or the validated backbone pool |

Precomputed-embedding training without a step limit requires the training count
to divide evenly by the batch size. The batch size must be a multiple of the
pool size, and the microbatch size must divide the pool size. In backbone-pool
mode, a full pass uses complete batches; any final incomplete batch is reported
in `run.json`.

**Microbatch size and anchor chunk size control different memory costs.**
Microbatches limit model-forward memory; anchor chunks limit similarity-matrix
memory. Every anchor still compares against all candidate residues in its pool.
Gradient caching replays microbatches to accumulate full-pool gradients without
keeping all encoder graphs in memory; smaller microbatches do not shrink the
negative pool. Larger pools increase contrastive computation and memory use.

Other validated settings cover MLM corruption, temperature, AdamW betas/decay,
gradient clipping and the random seed. CUDA execution uses BF16 autocast with
FP32 parameters, gradients and contrastive softmax. Python, NumPy and PyTorch
random-number generators are seeded; cuDNN deterministic mode is enabled, but
PyTorch's global deterministic-algorithms mode is not forced. Exact repeatability
across runs, hardware or software versions is not guaranteed.
Override the top-level seed with `seed=123`; it controls initialization,
training randomness and diagnostic validation masking. Set `sampling_seed`
independently to hold record sampling fixed while varying training seeds (or
vice versa). When `ablation_metadata` sidecars (`quality_metadata.parquet`,
`training_clusters.parquet`, and audit/completion markers) are present in a
backbone pool, they are validated by record ID, recorded in `run.json`, and
used for `training.sampling_policy=cluster_balanced`.

## Monitor training and validation

The terminal shows startup milestones, a progress bar with update count, elapsed
time, ETA, training losses and the latest validation MLM loss, and a protein
counter during validation. Final training and validation metrics are saved in
`run.json`. Every run also writes `metrics.jsonl` locally, regardless of W&B settings.
Each JSON line has an `event` (`train` or `validation`), `step`, and elapsed
wall-clock seconds since reporting began. Entries are flushed immediately;
completed updates remain recorded even if subsequent validation fails.

Training entries include losses, gradient norm before clipping, learning rates,
per-update aligned/masked residue counts, cumulative sampled proteins and processed
residues (including repetitions), and proteins/residues per second.
`teacher_collation_seconds` includes sampling, data loading, and target generation;
`student_backward_seconds` includes gradient caching/replay, clipping, and the
optimizer update. `step_seconds` and throughput exclude validation and reporting.
Validation entries contain the diagnostic metrics and `validation_seconds`.

CUDA entries include `gpu_peak_allocated_bytes` and `gpu_peak_reserved_bytes`.
These are cumulative PyTorch allocator peaks since reporting began, including
validation and resident models, not per-update peaks or total device usage.
The final peaks are also saved in `run.json`; CPU runs omit CUDA memory fields.
Per-update curves are additionally sent to W&B when enabled.

Validation runs **before training, every `training.validation_interval` updates,
and after the final update**. It evaluates every validation protein, with fixed
corruption masks and deterministic source/ID ordering.
This measures the **unweighted MLM loss** only, not latent alignment or
downstream performance.
Validation does not choose a checkpoint or determine when training ends.

### Enable Weights & Biases

W&B is disabled by default. After authenticating separately, append:

```bash
wandb.enabled=true \
wandb.entity=YOUR_USERNAME_OR_TEAM \
wandb.project=amplify \
wandb.run_name=amplify-latent-alignment
```

`wandb.entity` is a W&B username or team, not necessarily an organization slug.
When enabled, W&B uses its standard SDK settings.
Training metrics appear under `train/*` and diagnostic metrics under
`validation/*`. The logger records settings and metrics, not model weights,
source code, protein sequences or embedding targets.

## Required inputs

### Student checkpoint

Supply a complete native AMPLIFY checkpoint: weights, model configuration,
tokenizer assets and local Python referenced by `auto_map`. Both single-file
and split-file model layouts are supported and preserved on export.
The supported interface has `amplify.norm` and one pretrained `lm_head`;
the loader does not convert architectures or replace missing weights.

Vocabulary size and PAD/MASK/BOS/EOS IDs come from checkpoint assets.
Tokenization must preserve one token per residue plus BOS/EOS, agree with the
model, and support every dataset residue. Positional capacity must cover the
longest actual sequence plus those two tokens. Inputs are never cropped.

### Embedding dataset

```text
dataset.json
embeddings/
  protein-a.parquet
  protein-b.parquet
  ...
```

The manifest contains `metadata` and `records`. Records identify the protein,
chain, source, train/validation split, uppercase sequence, ordered residue IDs,
and relative embedding path.

Only `parquet_per_protein_v1` is supported. Each file contains one row per
residue, row-identity columns and float32 embedding features.
`metadata.embedding_schema.feature_columns` defines their order and dimension.
Files are checked for schema, metadata, finite nonzero values and residue
identity when loaded. Input file checksums are not computed or verified.

Teacher details in `metadata.structural_teacher` are optional provenance, not
training settings. No teacher identity is required.
Supplied dimension declarations must agree with the feature columns; model and
revision declarations must agree when present in both manifest and file metadata.
Original dataset metadata is preserved in the run's provenance.

Training IDs and sequences must be unique, and train/validation splits must be
nonempty and sequence-disjoint. Input validation does not establish biological
independence: audit homology and downstream benchmark overlap separately.

## Outputs

```text
<output_dir>/
  amplify/               # Standalone native model, tokenizer and code
  run.json               # Resolved settings, provenance and final metrics
  metrics.jsonl          # Per-step training and validation metrics
  sampled_records.jsonl  # Per-step ordered sampled record IDs (and cluster IDs when available)
```

Pass **`<output_dir>/amplify`** to downstream evaluation as the model checkpoint.
It does not need the original student directory or structure embeddings. Load
checkpoint-owned code in a fresh process to avoid global model/kernel
registration collisions.

`run.json` is written before training with the resolved settings and provenance,
then updated with final metrics and a completed status after export. If
interrupted, retain the incomplete output for diagnosis and restart with a fresh
directory. It records input paths and metadata but does not contain file hashes.
