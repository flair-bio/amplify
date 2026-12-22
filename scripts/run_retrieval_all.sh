#!/bin/bash -l
#SBATCH --job-name=retrieval_all
#SBATCH --partition=long
#SBATCH --constraint=80gb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=220G
#SBATCH --time=2-00:00:00
#SBATCH --output=/network/scratch/o/oseaj/amplify/evaluation_data/logs/retrieval_all_%A_%a.out
#SBATCH --error=/network/scratch/o/oseaj/amplify/evaluation_data/logs/retrieval_all_%A_%a.err

set -euo pipefail

ROOT="${EVALUATION_ROOT:-/network/scratch/o/oseaj/amplify/evaluation_data}"
REPO="${AMPLIFY_REPO:-/home/mila/o/oseaj/projects/amplify}"
ENV_DIR="${AMPLIFY_ENV:-$REPO/.venv}"
ESMC_ENV="${ESMC_ENV:-$ROOT/venvs/esmc}"
CONFIGS="$REPO/modules/evaluate/configs"
DATA_ROOT="${DATA_ROOT:-$ROOT/upload_data/evaluation-suite-2026-12-17-retrieval}"
CHECKPOINTS="${CHECKPOINTS:-$ROOT/checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/eval_results/retrieval_all}"
EVAL_TMP="${EVAL_TMP:-$ROOT/eval_tmp/retrieval_all}"
RUN_ID="${RUN_ID:-run01}"

models=(
    esm1b_t33_650M_UR50S
    esm2_t6_8M_UR50D
    esm2_t12_35M_UR50D
    esm2_t30_150M_UR50D
    esm2_t33_650M_UR50D
    esm2_t36_3B_UR50D
    esm2_t48_15B_UR50D
    ESMC-300M
    ESMC-600M
    ESMC-6B
    amplify-120m
    amplify-350m
    amplify-b
    amplify-c
)
tasks=(retrieval_ec retrieval_go)

if (( $# > 1 )) || [[ $# == 1 && "$1" != "--dry-run" ]]; then
    echo "Usage: bash $0 [--dry-run]" >&2
    exit 1
fi

for config in "$CONFIGS/config.yaml" "$CONFIGS/tasks/retrieval.yaml"; do
    [[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 1; }
done
for task in "${tasks[@]}"; do
    [[ -f "$CONFIGS/datasets/$task.yaml" && -d "$DATA_ROOT/$task/protocol" ]] || {
        echo "Missing dataset or config: $task" >&2; exit 1;
    }
done
for model in "${models[@]}"; do
    [[ -f "$CHECKPOINTS/$model/config.json" ]] || {
        echo "Missing checkpoint: $CHECKPOINTS/$model" >&2; exit 1;
    }
done
for env in "$ENV_DIR" "$ESMC_ENV"; do
    [[ -x "$env/bin/python" ]] || {
        echo "Missing evaluation environment: $env" >&2; exit 1;
    }
done

count=$((${#models[@]} * ${#tasks[@]}))
if [[ "${1:-}" == "--dry-run" ]]; then
    echo "$count retrieval jobs; results: $OUTPUT_DIR"
    for ((i = 0; i < count; i++)); do
        printf '%2d  %-24s %s\n' "$i" \
            "${models[i / ${#tasks[@]}]}" "${tasks[i % ${#tasks[@]}]}"
    done
    exit 0
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    [[ "${SLURM_JOB_NAME:-}" != retrieval_all ]] || {
        echo "Expected a retrieval array task" >&2; exit 1;
    }
    mkdir -p "$ROOT/logs"
    exec sbatch --array="0-$((count - 1))%4" "$(realpath "${BASH_SOURCE[0]}")"
fi

[[ "$SLURM_ARRAY_TASK_ID" =~ ^[0-9]+$ ]] &&
    (( 10#$SLURM_ARRAY_TASK_ID < count )) || {
        echo "Invalid array task ID: $SLURM_ARRAY_TASK_ID" >&2; exit 1;
    }
index=$((10#$SLURM_ARRAY_TASK_ID))
model="${models[index / ${#tasks[@]}]}"
task="${tasks[index % ${#tasks[@]}]}"
if [[ "${SLURM_RESTART_COUNT:-0}" != 0 ]]; then
    RUN_ID="${RUN_ID}-restart${SLURM_RESTART_COUNT}"
fi
environment="$ENV_DIR"
[[ "$model" != ESMC-* ]] || environment="$ESMC_ENV"

export CUDA_HOME=/apps/cuda/13.2.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$environment/lib/python3.12/site-packages/nvidia/cudnn/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export POLARS_MAX_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="$ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "Evaluating $model on $task; output: $OUTPUT_DIR"
cd "$REPO"
exec "$environment/bin/python" -m accelerate.commands.accelerate_cli launch \
    --config_file "$CONFIGS/accelerate/local.yaml" \
    --num_processes 1 \
    --num_cpu_threads_per_process "$OMP_NUM_THREADS" \
    --module modules.evaluate.src.run_evaluate \
    "$CONFIGS/config.yaml" \
    "$CONFIGS/tasks/retrieval.yaml" \
    "$CONFIGS/datasets/$task.yaml" \
    "workspace.model_name=$model" \
    "workspace.model_repo_id=$CHECKPOINTS/$model" \
    "workspace.dataset_repo_id=$DATA_ROOT/$task" \
    workspace.dataset_revision=null \
    "workspace.output_dir=$OUTPUT_DIR" \
    "workspace.tmp_path=$EVAL_TMP" \
    "workspace.run_id=$RUN_ID" \
    steps.prepare.embedding_batch_size=1 \
    steps.prepare.embedding_cache.max_cache_gb=12
