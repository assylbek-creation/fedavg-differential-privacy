# MLDS 490 — Assignment 3: Federated Learning and Differential Privacy

FedAvg written from scratch (PyTorch + NumPy only) on the 100-client Federated EMNIST subset (62 classes),
a Ray Core version with one Actor per selected client, and Laplace input perturbation for differential privacy.
Model everywhere: 784 → 128 (ReLU) → 62.

The report is `report/report.pdf` (sources: `report/report.tex`). All commands run from the repository root.

## Setup

```bash
python3.12 -m venv env && source env/bin/activate
pip install -r requirements.txt          # torch 2.15, ray 2.60, numpy, scipy, matplotlib
# data: unzip Assignment3-data.zip (Canvas) into data/  ->  data/Assignment3-data/{train_data,test_data}.npy
```

Every experiment runs on a CPU. One 500-round FedAvg run takes 1–5 min; the sweeps were run on Quest
(Northwestern HPC) as Slurm arrays with 1 CPU per run (`slurm/`), and the same commands work locally with
`sh scripts/run_jobs.sh <jobs file> <parallel jobs>`.

## Code layout

| path | content |
|---|---|
| `fl/data.py` | loading, preprocessing (flatten, invert), per-client 80/20 split, IID redeal (test only) |
| `fl/model.py` | the MLP, flat parameter get/set, evaluation |
| `fl/client.py` | `Client.local_update` = ClientUpdate of FedAvg (E epochs of minibatch SGD on local data) |
| `fl/fedavg.py` | the server: client sampling, n_k-weighted aggregation, global evaluation, logging |
| `fl/ray_exec.py` | Ray Core executor: one `ClientActor` per selected client and round, 1 CPU each |
| `fl/dp.py` | Laplace perturbation X' = X + Lap(0, b) |
| `experiments/` | training CLI, final test evaluation, centralised baseline, Part-2 analysis, plots |
| `tests/` | validation experiments (below) |
| `slurm/`, `scripts/` | Quest job scripts and job lists |

## Part 1.1 — FedAvg

```bash
python experiments/train.py --C 0.1 --E 5 --B 20 --lr 0.3 --rounds 500 --seed 0 --out results/grid/C0.1_E5/s0
sh scripts/run_jobs.sh scripts/lr_jobs.txt 8      # learning-rate sweep (300 rounds)
sh scripts/run_jobs.sh scripts/grid_jobs.txt 12   # C in {0.01,0.02,0.05,0.1} x E in {1,5,10,20} x 3 seeds
python experiments/evaluate.py results/grid/C0.1_E5/s*   # chosen configuration -> held-out test accuracy
python experiments/centralized.py                        # centralised upper bound (same MLP, pooled data)
```

## Part 1.2 — Ray

```bash
python experiments/train.py --ray --m 4 --rounds 500 --E 5 --B 20 --lr 0.3 --out results/ray/m4_s0
python experiments/evaluate.py results/ray/m4_s0
sbatch slurm/ray.sh                                      # the same on a Quest node + the Ray tests
```

## Part 2 — Laplace perturbation

```bash
sbatch --array=1-153 slurm/array.sh scripts/part2_jobs.txt    # b x lr x 3 seeds (+ IID runs)
sbatch --array=1-117 slurm/array.sh scripts/part2b_jobs.txt   # lr = 0.003 and the fresh-noise / clip ablations
python experiments/part2_analysis.py dp dp_fresh dp_clip     # per-b lr selection, test accuracy, membership inference
python experiments/plots.py                                  # all figures -> report/figures/
```

## Results in the repository

`results/` holds the metrics of every run (`run.json`: per-round train/val loss and accuracy, `test.json`,
`summary.json` of the Part-2 analysis). To keep the repository small, model weights (`params.npy`) are committed
only for the chosen Part-1 configuration (`results/grid/C0.1_E5/s{0,1,2}`) and the Ray run (`results/ray/m4_s0`);
every other run is reproduced by its line in `scripts/*_jobs.txt`. The report figures are regenerated from
`results/` by `python experiments/plots.py` and the numbers in the text by `python report/make_numbers.py`.

## Validation experiments

| id | command | what it does | how it validates |
|---|---|---|---|
| T1 | `python tests/check_fedavg.py t1` | C = 1, E = 1, full-batch local GD for 30 rounds vs an independent centralised GD on the pooled data | must agree to float32 round-off; the uniform-average mutant must not; regression check that a client never writes into the server's weight vector |
| T2 | `... t2` | E local GD steps per round vs E centralised steps, non-IID and IID | deviation 0 at E = 1, increasing in E, smaller for IID |
| T3 | `... t3` | K = 1: FedAvg vs a separately written SGD loop | bit-identical weights (incl. a last batch of size 1) |
| T4 | `... t4` | two runs with the same seed, one with another seed | bit-identical vs different |
| T5 | `... t5` | client sampling over 3000 rounds; m for C·K < 1 and C > 1 | distinct clients each round, χ² uniformity, m clipped to [1, K] |
| T6 | `... t6` | labels permuted within each client's training split | validation accuracy must stay at the majority-class rate |
| T7 | `... t7` | train/val/test disjointness, duplicate images | counts reported |
| T8 | `... t8` | first 10 rounds traced | aggregation recomputed independently, every local loss decreases, initial loss = ln 62 |
| T9 | `scripts/part2_jobs.txt` (iid lines), `experiments/centralized.py` | IID redeal of the same data; centralised training | IID ≥ non-IID; FedAvg reaches the centralised bound |
| T10 | `python experiments/drift_viz.py` | client-drift fans in PCA space + update coherence | coherence decreases with E |
| R1/R2 | `python tests/check_ray.py r1` | Ray vs sequential (20 rounds); actors alive after each round, PIDs, concurrency | bit-identical weights; 0 live actors; 4 new processes per round; ≤ 4 concurrent |
| R3 | `python tests/check_ray.py r3` | 1/2/4 CPUs for the 4 actors, E = 1/50/500/2000 | identical weights for every CPU count, concurrency ≤ CPUs, timing |
| R4 | `python tests/check_ray.py r4` | a worker process is killed once / twice | retry → identical to failure-free run; drop → identical to a reference without that client |
| D1 | `python tests/check_dp.py d1` | the noise actually added to the client data | variance 2b², E|ε| = b, KS test on 20 chunks, no pixel correlation, same noise every round |
| D2 | `python tests/check_dp.py d2` | b = 0; b from 1e-7 to 0.1 | b = 0 bit-identical to Part 1; #ReLU flips ∝ b, weight deviation ∝ √b |
| D3 | `experiments/part2_analysis.py` | membership inference vs b; fresh-noise and clipping ablations | AUC 0.5 = no leakage |

Results of the tests are written to `results/tests/*.json`.
