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
  modules/post_train/configs/config.yaml \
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

To compute targets from the released backbone dataset instead of precomputed
embeddings, set:

```bash
dataset.kind=backbone_pool \
dataset.path=/absolute/path/to/atlas_backbones_release \
teacher.checkpoint=/absolute/path/to/miae-l \
training.max_steps=100
```

The local directory must contain `shards/train-*.parquet` and
`shards/validation-*.parquet`. Alternatively, set `dataset.path` to
`flair-bio/amplify-structural-data` and optionally `dataset.revision` to a Hub
commit. The resolved Hub commit is recorded in `run.json`. No SQLite index,
`records.parquet`, or separate metadata is required. Dataset files are never
modified; Hub caches and run outputs must be outside the dataset directory.

The loader trusts the supplied splits and streams rows from Parquet. It scans
the length and requested quality columns once at startup to count eligible
training proteins and check model context length. Set `dataset.min_ptm` and/or
`dataset.min_mean_plddt` to filter training only; missing scores fail an active
filter. Validation remains unchanged. Both scores use a 0–1 scale; this release
already requires pTM >= 0.60 and mean pLDDT >= 0.80.

Training uses seeded buffered shuffling, which approximates rather than
guarantees uniform record order; nearby records can remain correlated.
`training.shuffle_buffer_size` controls its memory/randomness tradeoff.
Cluster-balanced sampling is not supported. The MiAE-L checkpoint is loaded
once from `teacher.checkpoint`; its encoder is frozen, and its per-residue
targets are computed on demand. The `post_train` extra installs the pinned
TEDBench package providing its model architecture. Run
`uv sync --extra post_train` before using `uv run --no-sync`.

### Use a pre-downloaded Hugging Face embedding dataset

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

### Alternatively, load an embedding dataset directly from the Hub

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
   Alternatively, `alignment.loss=siglip` uses the SigLIP sigmoid loss, which
   scores every sequence/structure residue pair in the pool independently.

```text
loss = mlm.loss_weight * MLM loss
     + alignment.loss_weight * latent alignment loss
```

The default MLM and alignment weights are `1.0` and `0.5`, respectively.
Sequence features are captured just before the encoder's final normalization.
The entire native sequence model, including its MLM decoder, is updated
alongside the new projections and temperature. Structure targets remain fixed.
The MiAE-L encoder is loaded once only in `backbone_pool` mode.

Set `mlm.loss_weight=0` for **latent-only** training, which skips the MLM
forward and roughly halves the compute per update.

Training runs for `training.epochs` passes over the training split (default 1),
reshuffled each epoch. The last batch may be smaller than
`training.batch_size`; its records and partial contrastive pool are included.
To train for a fixed number of updates, set `training.max_steps`, which
overrides `training.epochs`.

Set `training.checkpoint_steps` to export evaluable student checkpoints at
optimizer updates during one continuous run. Each `step_<N>` directory
contains `amplify/` and a resumable `training_state.pt`. The root `amplify/`
remains the final student export, with a matching `training_state.pt`.
`record_trace.jsonl` records `[optimizer_step, position_in_batch, record_id]`
for every draw; complete passes verify draw count and unique ID coverage.
`training_seed` and `sampling_seed` can be set independently; when omitted,
both inherit `seed`.

To continue from any resumable state, keep the same output directory and all
settings except the run horizon, then set `resume_from` to the state file (or
its containing checkpoint directory). For example:

```bash
resume_from=/path/to/run/step_150/training_state.pt \
training.max_steps=1000
```

The state includes the student and LoRA parameters, projections,
temperature/bias, AdamW state, RNG state and data-stream position. Restoring
does not repeat optimizer updates or add already-consumed records to the trace.

To fine-tune with **LoRA** instead of updating the whole student, set
`lora.enabled=true`. The student is frozen and low-rank adapters are trained on
its attention and feed-forward layers (`lora.target_modules`), with
`training.encoder_lr` as their learning rate; LoRA usually needs a much higher
rate than full fine-tuning (e.g. `1e-4`). Adapters are merged into the exported
checkpoints, so they load and evaluate like any other student.

### Design choices

These differ deliberately from the reference paper and its legacy code:

- **Pre-norm alignment features.** Sequence features are taken just *before* the
  encoder's final normalization, rather than from the post-norm last layer.
- **Large contrastive pool.** Negatives come from a pool of
  `alignment.pool_proteins` proteins (default 256) spread across microbatches,
  using a gradient cache to keep memory low.
- **Separate clean forward.** Alignment features come from an unmasked forward,
  separate from the masked MLM forward.
- **Single device.** Training runs on one GPU (or CPU for small checks).

## Configure a run

Edit [`configs/config.yaml`](configs/config.yaml), or append
`key=value` overrides to the command. YAML files merge left to right, followed by
terminal overrides. Relative paths resolve from your shell's working directory.

The supplied YAML uses:

| Setting | Value | Meaning |
| --- | --- | --- |
| `training.epochs` | 1 | Passes over the training split, including a partial final batch |
| `training.max_steps` | `null` | Number of updates; overrides `training.epochs` when set |
| `training.checkpoint_steps` | `[]` | Optimizer steps for intermediate student and resumable-state exports |
| `training.batch_size` | 256 | Proteins contributing to one optimizer update |
| `alignment.pool_proteins` | 256 | Proteins sharing contrastive negatives; one pool per update |
| `training.microbatch_size` | 32 | Proteins processed in each model forward |
| `training.anchor_chunk_size` | 1024 | Residue anchors processed per contrastive similarity block |
| `alignment.loss` | `infonce` | Alignment loss: `infonce` or `siglip` |
| `alignment.projection_dim` | 512 | Shared sequence/structure embedding dimension |
| `mlm.loss_weight` | 1.0 | MLM contribution to the total loss |
| `alignment.loss_weight` | 0.5 | Alignment contribution to the total loss |
| `training.encoder_lr` | `3e-6` | Learning rate for the pretrained encoder and MLM decoder (or LoRA adapters) |
| `training.head_lr` | `1e-3` | Learning rate for projections, temperature and SigLIP bias |
| `training.validation_interval` | 25 | Optimizer updates between diagnostic validations |
| `lora.enabled` | `false` | Train low-rank adapters instead of the whole student |
| `lora.rank` / `lora.alpha` | 8 / 16 | Adapter rank and scaling (`alpha / rank`) |

The batch size must be a multiple of the pool size, and the microbatch size must
divide the pool size. The batch size must not exceed the number of training
proteins.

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
sampling, training randomness and diagnostic validation masking. Backbone
shuffling also depends on the shuffle buffer size and dataset shard layout.

## Monitor training and validation

The terminal shows startup milestones, a progress bar with update count, elapsed
time, ETA, training losses and the latest validation MLM and latent losses, and a
protein counter during validation. Final training and validation metrics are saved in
`run.json`; per-update curves are sent to W&B when enabled.

Validation runs **before training, every `training.validation_interval` updates,
and at the end of every epoch and of training**. It evaluates every validation
protein with fixed masks and reports:

- `mlm`, `balanced_mlm` and per-source `sources/*`: the **unweighted MLM loss**;
- `latent`: the configured alignment loss (InfoNCE or SigLIP) over pools of
  `alignment.pool_proteins` validation proteins;
- `retrieval_accuracy`: the fraction of residues whose sequence projection
  ranks its own structure embedding first within the pool.

Compare `latent` only across runs with the same pool size and loss; retrieval
accuracy is comparable across losses. These are health checks, not measures of
downstream performance.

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
Training metrics appear under `train/*` (including the current temperature and,
for SigLIP, the bias) and diagnostic metrics under `validation/*`. The logger records settings and metrics, not model weights,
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
Every file is checked at startup, so a bad file stops the run before training.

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
  step_150/amplify/    # Optional evaluable export at an optimizer step
  step_150/training_state.pt
  record_trace.jsonl   # Draw order and record IDs
  training_state.pt    # Final resumable state
  ...
  epoch_<N-1>/amplify/
  amplify/             # Final export, after the last update
  training_state.pt    # Final resumable state
  run.json             # Resolved settings, provenance, metrics and exports
```

Pass **`<output_dir>/amplify`** (or any `step_<k>/amplify`) to downstream evaluation
as the model checkpoint. `run.json` lists every export under `checkpoints`, with its
epoch, update step and validation metrics.
It does not need the original student directory or structure embeddings. Load
checkpoint-owned code in a fresh process to avoid global model/kernel
registration collisions.

`run.json` is written before training with the resolved settings and provenance,
updated after each intermediate export, then updated with final metrics and a
completed status after the final export. If
interrupted, retain the incomplete output for diagnosis and restart with a fresh
directory. It records input paths and metadata but does not contain file hashes.
