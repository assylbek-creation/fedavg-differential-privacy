"""Train FedAvg (sequential or Ray) and save history + final weights.

Example:
  python experiments/train.py --rounds 300 --C 0.1 --E 5 --B 20 --lr 0.05 --out results/main/s0
  python experiments/train.py --ray --m 4 --out results/ray/s0
  python experiments/train.py --noise-b 0.5 --out results/dp/b0.5/s0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

from fl.client import LocalConfig
from fl.data import load_federated
from fl.fedavg import FLConfig, run_fedavg


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--C", type=float, default=0.1)
    p.add_argument("--m", type=int, default=0, help="clients per round (overrides C)")
    p.add_argument("--E", type=int, default=5)
    p.add_argument("--B", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-b", type=float, default=0.0)
    p.add_argument("--noise-mode", choices=["fixed", "fresh"], default="fixed")
    p.add_argument("--clip", action="store_true")
    p.add_argument("--iid", action="store_true", help="validation experiment: redeal data IID")
    p.add_argument("--weighting", choices=["n", "uniform"], default="n")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--ray", action="store_true")
    p.add_argument("--num-cpus", type=int, default=None)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    datas, _ = load_federated(seed=a.seed, iid=a.iid)   # the test split is not even passed to training
    local = LocalConfig(E=a.E, B=a.B, lr=a.lr, seed=a.seed, noise_b=a.noise_b, noise_mode=a.noise_mode,
                        clip=a.clip)
    cfg = FLConfig(rounds=a.rounds, C=a.C, m=a.m, local=local, weighting=a.weighting, eval_every=a.eval_every)
    executor = None
    if a.ray:
        from fl.ray_exec import RayExecutor
        executor = RayExecutor(datas, local, num_cpus=a.num_cpus, use_gpu=a.gpu)
    out = run_fedavg(cfg, datas, executor=executor, out_dir=a.out, verbose=not a.quiet)
    if a.ray:
        import json, ray
        Path(a.out, "ray_timeline.json").write_text(json.dumps(dict(
            timeline=executor.timeline, failures=executor.failures, alive_after=executor.alive_actors(),
            resources=ray.cluster_resources())))
        ray.shutdown()
    h = out["history"]
    if h["diverged_at_round"]:
        print(f"done: DIVERGED at round {h['diverged_at_round']} -> {a.out}"); return
    print(f"done: final train acc {h['train_acc'][-1]:.4f} val acc {h['val_acc'][-1]:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
