#!/bin/bash
#SBATCH --job-name=campus_rag
#SBATCH --partition=batch.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a30:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@60

set -euo pipefail
umask 077

cd "${PROJECT_DIR:?}"
PYTHON="${VENV_PATH:?}/bin/python"
export HF_HOME="${HF_HOME:-$HOME/data/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}/campus_rag_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"

trap 'echo "Interrupted; partial results retained." >&2; exit 143' TERM INT

"$PYTHON" -m unittest discover -s tests -v

if [[ -z "${BASE_RUN:-}" ]]; then
    BASE_RUN="$RUN_DIR/index"
    index_args=(--corpus "$CORPUS_PATH" --run "$BASE_RUN" --cases "${EVAL_CASES:-30}" --seed "${EVAL_SEED:-42}")
    "$PYTHON" pipeline.py preflight "${index_args[@]}"
    "$PYTHON" pipeline.py index "${index_args[@]}"
    if [[ -n "${EVAL_DATASET:-}" ]]; then
        "$PYTHON" pipeline.py synthesize "${index_args[@]}" --dataset "$EVAL_DATASET"
    else
        "$PYTHON" pipeline.py synthesize "${index_args[@]}"
    fi
    EVAL_DATASET="$BASE_RUN/cases.jsonl"
else
    EVAL_DATASET="${EVAL_DATASET:-$PROJECT_DIR/evaluation_sets/dev_v1.jsonl}"
fi

EVALUATION_DIR="$RUN_DIR/evaluation"
"$PYTHON" compare_retrieval.py --base-run "$BASE_RUN" --corpus "$CORPUS_PATH" --dataset "$EVAL_DATASET" --run "$EVALUATION_DIR"

for stage in answer judge report; do
    "$PYTHON" pipeline.py "$stage" --corpus "$CORPUS_PATH" --run "$EVALUATION_DIR"
done

"$PYTHON" ask.py --run "$EVALUATION_DIR" --question "What are WSU's Shocker PROUD service standards?" > "$EVALUATION_DIR/example_answer.log"
printf 'completed\n' > "$RUN_DIR/COMPLETE"
echo "Results: $EVALUATION_DIR"
