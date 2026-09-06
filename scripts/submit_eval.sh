#!/bin/bash
set -euo pipefail
umask 077

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_DIR
export VENV_PATH="${VENV_PATH:-$HOME/data/nlp_env}"
export CORPUS_PATH="${CORPUS_PATH:-$PROJECT_DIR/data/filtered/wsu_pages_clean.json}"
export RUN_DIR="${RUN_DIR:-$PROJECT_DIR/runs/$(date -u +%Y%m%dT%H%M%SZ)_$RANDOM}"

if [[ ! -x "$VENV_PATH/bin/python" ]]; then
    echo "Python environment missing. Set VENV_PATH; no environment was modified." >&2
    exit 1
fi
if [[ ! -s "$CORPUS_PATH" ]]; then
    echo "Corpus missing. Set CORPUS_PATH; no job was submitted." >&2
    exit 1
fi
if [[ -n "${BASE_RUN:-}" && ! -s "$BASE_RUN/index_manifest.json" ]]; then
    echo "BASE_RUN does not contain a saved index." >&2
    exit 1
fi
if [[ -e "$RUN_DIR/submitted_job.txt" ]]; then
    echo "This run was already submitted. Choose a new RUN_DIR." >&2
    exit 1
fi

mkdir -p "$RUN_DIR"
job_id=$(sbatch --parsable --output="$RUN_DIR/slurm-%j.log" "$PROJECT_DIR/scripts/evaluate.sbatch")
printf '%s\n' "$job_id" > "$RUN_DIR/submitted_job.txt"
printf 'Job: %s\nRun directory: %s\n' "$job_id" "$RUN_DIR"
