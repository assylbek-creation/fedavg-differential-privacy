"""Validation experiments for the Ray Core executor (Part 1.2).

  python tests/check_ray.py           # all
  python tests/check_ray.py r1 r4

R1  Equivalence: FedAvg with Ray actors (m = 4) must give bit-identical global weights to the sequential
    reference implementation for the same seed (the parallel schedule may not change the mathematics).
R2  Lifecycle & resources: after every round 0 ClientActor instances are alive, each round uses 4 new worker
    processes (fresh PIDs), at most min(4, #CPUs) actors train concurrently, 1 CPU per actor.
R3  Scaling: wall-clock per round for sequential vs Ray with 1, 2, 4 CPUs and E = 1, 50, 500, 2000. Prediction:
    with 1 CPU the 4 actors serialise (~4x the 4-CPU training time); the actor start-up overhead dominates
    for small E, so Ray only pays off when local work is large.
R4  Fault tolerance: a worker killed once is retried and the round is bit-identical to a failure-free one;
    a client that fails twice is dropped and the server averages the survivors with renormalised weights.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import ray
import torch

from fl.client import LocalConfig
from fl.data import load_federated
from fl.fedavg import FLConfig, run_fedavg, SequentialExecutor, aggregate
from fl.ray_exec import RayExecutor, available_cpus

OUT = ROOT / "results" / "tests"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
DATAS, _ = load_federated(seed=0)
LOCAL = LocalConfig(E=5, B=20, lr=0.3, seed=0)


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(json.dumps({k: v for k, v in obj.items() if k not in ("timeline",)}, indent=1, default=float)[:2500])


def restart(num_cpus=None):
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=num_cpus or available_cpus(), include_dashboard=False, log_to_driver=False)


class Probe(RayExecutor):
    """RayExecutor that records the number of live actors after each round."""
    def run_round(self, *a, **k):
        r = super().run_round(*a, **k)
        self.alive_after_round.append(self.alive_actors())
        return r


def r1_r2():
    cfg = FLConfig(rounds=20, m=4, local=LOCAL, eval_every=20)
    seq = run_fedavg(cfg, DATAS, verbose=False)
    restart()
    ex = Probe(DATAS, LOCAL)
    par = run_fedavg(cfg, DATAS, executor=ex, verbose=False)
    tl = np.array([t[:7] for t in ex.timeline]); pids = [t[7] for t in ex.timeline]
    pid_by_round = {}
    for t, p in zip(ex.timeline, pids):
        pid_by_round.setdefault(t[0], set()).add(p)
    # max number of actors simultaneously in train(): sweep over [t_start, t_end] intervals
    ev = sorted([(s, 1) for s in tl[:, 4]] + [(e, -1) for e in tl[:, 5]])
    conc = np.max(np.cumsum([d for _, d in ev]))
    r1 = dict(max_abs_diff=float(np.abs(seq["params"] - par["params"]).max()),
              bit_identical=bool(np.array_equal(seq["params"], par["params"])),
              val_acc_seq=seq["history"]["val_acc"][-1], val_acc_ray=par["history"]["val_acc"][-1])
    r1["PASS"] = r1["bit_identical"]
    save("r1_ray_equivalence", r1)
    r2 = dict(alive_after_each_round=ex.alive_after_round, actors_per_round=[len(v) for v in pid_by_round.values()],
              distinct_pids_total=len(set(pids)), rounds=len(pid_by_round), max_concurrent_training=int(conc),
              cluster_cpus=ray.cluster_resources()["CPU"],
              mean_spawn_s=float(np.mean(tl[:, 4] - tl[:, 2])), mean_train_s=float(np.mean(tl[:, 5] - tl[:, 4])),
              timeline=ex.timeline)
    r2["PASS"] = bool(all(a == 0 for a in ex.alive_after_round) and all(n == 4 for n in r2["actors_per_round"])
                      and r2["distinct_pids_total"] == 4 * len(pid_by_round) and conc <= 4)
    save("r2_ray_lifecycle", r2)


def r3():
    rows = []
    R = 3
    ref = {}
    for E in [1, 50, 500, 2000]:
        local = LocalConfig(E=E, B=20, lr=0.3, seed=0)
        cfg = FLConfig(rounds=R, m=4, local=local, eval_every=R)
        t0 = time.time(); ref[E] = run_fedavg(cfg, DATAS, verbose=False)["params"]
        rows.append(dict(E=E, mode="sequential", cpus=1, sec_per_round=(time.time() - t0) / R))
        for cpus in [1, 2, 4]:
            restart(cpus)
            ex = RayExecutor(DATAS, local)
            t0 = time.time(); w = run_fedavg(cfg, DATAS, executor=ex, verbose=False)["params"]
            tl = np.array([t[:7] for t in ex.timeline])
            ev = sorted([(s_, 1) for s_ in tl[:, 4]] + [(e_, -1) for e_ in tl[:, 5]])
            rows.append(dict(E=E, mode="ray", cpus=cpus, sec_per_round=(time.time() - t0) / R,
                             train_s=float(np.mean(tl[:, 5] - tl[:, 4])),
                             spawn_s=float(np.mean(tl[:, 4] - tl[:, 2])),
                             max_concurrent=int(np.max(np.cumsum([d for _, d in ev]))),
                             identical_to_sequential=bool(np.array_equal(w, ref[E]))))
            print(rows[-2] if cpus == 1 else "", rows[-1], flush=True)
    ok = all(r["identical_to_sequential"] and r["max_concurrent"] <= r["cpus"] for r in rows if r["mode"] == "ray")
    save("r3_ray_scaling", dict(rows=rows, PASS=bool(ok),
                                timeline_note="sec_per_round includes server-side evaluation once"))


def r4():
    cfg = FLConfig(rounds=4, m=4, local=LOCAL, eval_every=4)
    rng = np.random.default_rng([LOCAL.seed, 1])
    sel = [rng.choice(len(DATAS), size=4, replace=False) for _ in range(4)]
    victim = int(sel[2][1])                       # second client of round 3
    restart()
    clean = run_fedavg(cfg, DATAS, executor=RayExecutor(DATAS, LOCAL), verbose=False)
    ex1 = RayExecutor(DATAS, LOCAL, max_retries=1, inject_crashes={(3, victim): 1})
    retried = run_fedavg(cfg, DATAS, executor=ex1, verbose=False)
    ex2 = RayExecutor(DATAS, LOCAL, max_retries=1, inject_crashes={(3, victim): 2})
    dropped = run_fedavg(cfg, DATAS, executor=ex2, verbose=False)

    class DropSeq(SequentialExecutor):       # reference: same run, victim simply absent in round 3
        def run_round(self, cids, w, rnd, trace=False):
            return super().run_round([c for c in cids if not (rnd == 3 and c == victim)], w, rnd, trace)
    ref = run_fedavg(cfg, DATAS, executor=DropSeq(DATAS, LOCAL), verbose=False)
    res = dict(victim=victim, round3_clients=[int(c) for c in sel[2]],
               retry_failures=ex1.failures, retry_identical_to_clean=bool(np.array_equal(clean["params"], retried["params"])),
               drop_failures=ex2.failures, drop_identical_to_reference=bool(np.array_equal(dropped["params"], ref["params"])),
               drop_vs_clean_max_diff=float(np.abs(dropped["params"] - clean["params"]).max()),
               alive_after=ex2.alive_actors())
    res["PASS"] = bool(res["retry_identical_to_clean"] and res["drop_identical_to_reference"]
                       and len(ex1.failures) == 1 and len(ex2.failures) == 2 and res["alive_after"] == 0)
    save("r4_ray_faults", res)


TESTS = dict(r1=r1_r2, r2=r1_r2, r3=r3, r4=r4)

if __name__ == "__main__":
    names = sys.argv[1:] or ["r1", "r3", "r4"]
    for name in dict.fromkeys(names):
        print(f"===== {name}")
        TESTS[name]()
    ray.shutdown()
