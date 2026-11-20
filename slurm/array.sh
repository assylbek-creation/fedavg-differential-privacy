#!/bin/bash
# One Slurm array task = one line of a jobs file ("<out dir> <train.py args...>"), 1 CPU each.
# From the repository root on Quest:
#   sbatch --array=1-$(wc -l < scripts/part2_jobs.txt) slurm/array.sh scripts/part2_jobs.txt
# Defaults (overridden by later arguments on the line): 500 rounds, C=0.1, E=5, B=20, lr=0.3.
# Python env: $PYTHON, default ~/mlds_hw3/env (torch CPU, ray, numpy, scipy, matplotlib).
#SBATCH -A p30845
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 02:00:00
#SBATCH -J fl_array
#SBATCH -o logs/array_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${PYTHON:-$HOME/mlds_hw3/env/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS="$1"
read -r OUT ARGS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS")
if [ -f "$OUT/run.json" ]; then echo "skip $OUT (exists)"; exit 0; fi
echo "node $(hostname) task $SLURM_ARRAY_TASK_ID -> $OUT ($ARGS)"
# shellcheck disable=SC2086
"$PY" -u experiments/train.py --quiet --rounds 500 --C 0.1 --E 5 --B 20 --lr 0.3 --eval-every 5 $ARGS --out "$OUT"
