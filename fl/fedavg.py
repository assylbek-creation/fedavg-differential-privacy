"""FedAvg server (McMahan et al., 2017), written from scratch.

Each round t: sample m = max(1, round(C*K)) clients without replacement, send them w_t, every selected client
runs ClientUpdate, and the server sets w_{t+1} = sum_k n_k w_k / sum_k n_k (n_k = local training-set size,
which the server is allowed to know). The global model is evaluated on the union of all clients' train and
validation splits (= n-weighted average of the per-client metrics). Test data are never touched here.
"""
import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

from .client import Client, LocalConfig
from .data import ClientData
from .model import evaluate, make_model, get_flat, set_flat


@dataclass
class FLConfig:
    rounds: int = 200
    C: float = 0.1                 # fraction of clients per round
    m: int = 0                     # if > 0, overrides C: exactly m clients per round (Part 1.2 uses m = 4)
    local: LocalConfig = field(default_factory=LocalConfig)
    weighting: str = "n"           # "n" (FedAvg) or "uniform" (mutant used in tests)
    eval_every: int = 1
    eval_noisy: bool = True        # Part 2: also evaluate on the clients' perturbed train data


def n_per_round(cfg: FLConfig, K: int) -> int:
    m = cfg.m if cfg.m > 0 else int(round(cfg.C * K))
    return int(min(max(m, 1), K))   # edge cases: C*K < 0.5 still trains one client; never more than K


def aggregate(results: list[dict], weighting: str = "n") -> np.ndarray:
    if not results:
        raise ValueError("no client results to aggregate")
    w = np.array([r["n"] if weighting == "n" else 1.0 for r in results], dtype=np.float64)
    w /= w.sum()
    out = np.zeros_like(results[0]["params"], dtype=np.float64)
    for wi, r in zip(w, results):
        out += wi * r["params"].astype(np.float64)
    return out.astype(np.float32)


class SequentialExecutor:
    """Runs the selected clients one after another in this process (the reference implementation)."""
    name = "sequential"

    def __init__(self, datas: list[ClientData], local: LocalConfig):
        self.clients = [Client(d, local) for d in datas]

    def run_round(self, cids, global_flat, rnd, trace=False):
        return [self.clients[k].local_update(global_flat, rnd, trace=trace) for k in cids]

    def shutdown(self):
        pass


def global_metrics(model, clients: list[Client]) -> dict:
    agg = {}
    sets = {"train": [(c.data.x_train, c.data.y_train) for c in clients],
            "val": [(c.data.x_val, c.data.y_val) for c in clients]}
    if any(c.cfg.noise_b > 0 for c in clients):
        sets["train_noisy"] = [(c.x_train, c.data.y_train) for c in clients]
        sets["val_noisy"] = [(c.x_val, c.data.y_val) for c in clients]
    for name, parts in sets.items():
        L = A = N = 0
        for x, y in parts:
            l, a, n = evaluate(model, x, y)
            L += l; A += a; N += n
        agg[f"{name}_loss"] = L / N
        agg[f"{name}_acc"] = A / N
    return agg


def run_fedavg(cfg: FLConfig, datas: list[ClientData], executor=None, out_dir: str | Path | None = None,
               trace_rounds: int = 0, verbose: bool = True, init_flat: np.ndarray | None = None) -> dict:
    K = len(datas)
    m = n_per_round(cfg, K)
    seed = cfg.local.seed
    executor = executor or SequentialExecutor(datas, cfg.local)
    # server-side view used only for evaluation of the global model
    eval_clients = executor.clients if hasattr(executor, "clients") else [Client(d, cfg.local) for d in datas]
    model = make_model(seed)
    w = get_flat(model) if init_flat is None else init_flat.copy()
    sel_rng = np.random.default_rng([seed, 1])
    hist = dict(round=[], selected=[], time=[], mean_update_norm=[], mean_loss_before=[], mean_loss_after=[])
    traces = []

    def log_eval(t):
        set_flat(model, w)
        for k, v in global_metrics(model, eval_clients).items():
            hist.setdefault(k, []).append(v)
        hist.setdefault("eval_round", []).append(t)

    log_eval(0)
    t0 = time.time()
    for t in range(1, cfg.rounds + 1):
        cids = sel_rng.choice(K, size=m, replace=False)
        try:
            res = executor.run_round([int(c) for c in cids], w, t, trace=t <= trace_rounds)
        except Exception as e:   # edge case: divergence (e.g. large Laplace noise with a large lr)
            if "non-finite" not in str(e):
                raise
            hist["diverged_at_round"] = t
            if verbose:
                print(f"[{executor.name}] diverged at round {t}: {e}", flush=True)
            break
        w_new = aggregate(res, cfg.weighting)
        if t <= trace_rounds:
            traces.append(dict(round=t, w_before=w.copy(), w_after=w_new.copy(),
                               clients=[{k: v for k, v in r.items()} for r in res]))
        w = w_new
        hist["round"].append(t)
        hist["selected"].append([int(c) for c in cids])
        hist["time"].append(time.time() - t0)
        hist["mean_update_norm"].append(float(np.mean([r["update_norm"] for r in res])))
        hist["mean_loss_before"].append(float(np.mean([r["loss_before"] for r in res])))
        hist["mean_loss_after"].append(float(np.mean([r["loss_after"] for r in res])))
        if t % cfg.eval_every == 0 or t == cfg.rounds:
            log_eval(t)
            if verbose and (t % max(1, cfg.rounds // 10) == 0 or t == cfg.rounds):
                print(f"[{executor.name}] round {t:4d}  train acc {hist['train_acc'][-1]:.4f}  "
                      f"val acc {hist['val_acc'][-1]:.4f}  val loss {hist['val_loss'][-1]:.4f}  "
                      f"({hist['time'][-1]:.1f}s)", flush=True)
    hist.setdefault("diverged_at_round", None)
    executor.shutdown()
    out = dict(config=asdict(cfg), m=m, K=K, history=hist, params=w, traces=traces, executor=executor.name)
    if out_dir is not None:
        save_run(out, out_dir)
    return out


def save_run(out: dict, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in out.items() if k not in ("params", "traces")}
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1))
    np.save(out_dir / "params.npy", out["params"])


def load_run(out_dir):
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "run.json").read_text())
    meta["params"] = np.load(out_dir / "params.npy")
    return meta


def config_from_dict(d: dict) -> FLConfig:
    d = dict(d); d["local"] = LocalConfig(**d["local"])
    return FLConfig(**d)
