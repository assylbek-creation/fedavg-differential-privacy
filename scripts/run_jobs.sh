#!/bin/sh
# usage: sh scripts/run_jobs.sh <jobs file> <parallel jobs> [extra train.py args]
# every line of the jobs file is "<out dir> <train.py args...>"; defaults: C=0.1 E=5 B=20 lr=0.3, 500 rounds
jobs=$1; P=$2; shift 2
xargs -P "$P" -L 1 sh -c 'out=$0; python experiments/train.py --quiet --rounds 500 --C 0.1 --E 5 --B 20 --lr 0.3 --eval-every 5 '"$*"' "$@" --out $out' < "$jobs"
