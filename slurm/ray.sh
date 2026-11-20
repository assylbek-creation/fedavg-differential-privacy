#!/bin/bash
# Part 1.2 on one exclusive node: the Ray FedAvg run (4 actors per round, 1 CPU each), then the Ray
# validation tests R1-R4 (equivalence, lifecycle, scaling with 1/2/4 CPUs, fault injection).
#   sbatch slurm/ray.sh
#SBATCH -A p30845
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -J fl_ray
#SBATCH -o logs/ray_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${PYTHON:-$HOME/mlds_hw3/env/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAY_AUTH_MODE=disabled
export RAY_TMPDIR="${TMPDIR:-/tmp}/ray_$SLURM_JOB_ID"; mkdir -p "$RAY_TMPDIR"
echo "node $(hostname), $SLURM_CPUS_PER_TASK CPUs"
"$PY" -u experiments/train.py --ray --m 4 --num-cpus 5 --rounds 500 --C 0.1 --E 5 --B 20 --lr 0.3 \
    --eval-every 5 --out results/ray/m4_s0
"$PY" -u tests/check_ray.py r1 r3 r4
