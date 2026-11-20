"""Ray Core executor (Part 1.2): one Actor per selected client, created at the start of a round and killed
at its end. Each actor reserves 1 CPU (and 1 GPU only if requested and available) and receives only the
object reference of its own client's data, so local data is never shared between clients."""
import os
import time

import numpy as np
import ray

from .client import Client, LocalConfig
from .data import ClientData


@ray.remote
class ClientActor:
    def __init__(self, data: ClientData, local: LocalConfig):
        import torch
        torch.set_num_threads(1)   # 1 CPU per actor: avoid oversubscribing the cores reserved by Ray
        self.t_created = time.time()
        self.client = Client(data, local)

    def train(self, global_flat: np.ndarray, rnd: int, trace: bool = False, crash: bool = False) -> dict:
        t_start = time.time()
        if crash:                  # fault injection for the robustness test: the worker process dies
            os._exit(1)
        out = self.client.local_update(global_flat, rnd, trace=trace)
        out.update(t_created=self.t_created, t_start=t_start, t_end=time.time(), pid=os.getpid())
        return out


def available_cpus() -> int:
    """CPUs this process may use (Slurm cpuset on Quest); Ray would otherwise see every core of the node."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:   # macOS
        return os.cpu_count()


class RayExecutor:
    name = "ray"

    def __init__(self, datas: list[ClientData], local: LocalConfig, num_cpus: int | None = None,
                 use_gpu: bool = False, max_retries: int = 1, inject_crashes: dict | None = None):
        if not ray.is_initialized():
            ray.init(num_cpus=num_cpus or available_cpus(), include_dashboard=False, log_to_driver=False)
        self.local = local
        self.gpu = 1 if (use_gpu and ray.cluster_resources().get("GPU", 0) >= 1) else 0
        # one object-store entry per client; an actor is handed only the reference to its own data
        self.refs = [ray.put(d) for d in datas]
        self.n = [d.n_train for d in datas]
        self.max_retries = max_retries
        self.timeline = []       # (round, cid, t_round_start, t_created, t_start, t_end, t_killed, pid)
        self.failures = []
        self.alive_after_round = []
        self.inject = dict(inject_crashes or {})   # {(round, cid): number of attempts that crash}

    def _spawn(self, cid):
        return ClientActor.options(num_cpus=1, num_gpus=self.gpu, max_restarts=0).remote(self.refs[cid], self.local)

    def _crash(self, rnd, cid) -> bool:
        k = self.inject.get((rnd, cid), 0)
        if k > 0:
            self.inject[(rnd, cid)] = k - 1
            return True
        return False

    def slots(self) -> int:
        """How many 1-CPU actors fit at once (GPU-limited too if GPUs are requested)."""
        res = ray.cluster_resources()
        k = int(res.get("CPU", 1))
        if self.gpu:
            k = min(k, int(res.get("GPU", 1)))
        return max(1, k)

    def run_round(self, cids, global_flat, rnd, trace=False):
        """Trains the selected clients with at most `slots()` live actors. An actor holds its CPU for its whole
        lifetime, so creating all m actors up front deadlocks when m > #CPUs (found by test R3 with 1 CPU):
        actors are therefore started in waves and each one is killed as soon as its update is collected."""
        t0 = time.time()
        w_ref = ray.put(global_flat)        # broadcast once, not once per actor
        cap = min(self.slots(), len(cids))
        queue = [(c, 0) for c in cids]
        running = {}                        # future -> (cid, actor, tries)
        results = {}
        while queue or running:
            while queue and len(running) < cap:
                c, tries = queue.pop(0)
                actor = self._spawn(c)
                running[actor.train.remote(w_ref, rnd, trace, self._crash(rnd, c))] = (c, actor, tries)
            done, _ = ray.wait(list(running), num_returns=1)
            c, actor, tries = running.pop(done[0])
            try:
                out = ray.get(done[0])
                out["t_killed"] = time.time()
                results[c] = out
            except ray.exceptions.RayActorError as e:
                # edge case: actor/worker process died. Application errors (e.g. divergence) are RayTaskErrors
                # and are re-raised -- silently dropping them would hide bugs. A dead client is retried on a
                # fresh actor; if it keeps failing it is dropped for this round and the server renormalises the
                # weights over the survivors.
                self.failures.append(dict(round=rnd, cid=c, error=type(e).__name__))
                if tries < self.max_retries:
                    queue.insert(0, (c, tries + 1))
            ray.kill(actor, no_restart=True)  # actors only live for their client's update (memory overhead)
        # keep the selection order so that the server's float summation is identical to the sequential run
        ordered = [results[c] for c in cids if c in results]
        for r in ordered:
            self.timeline.append((rnd, r["cid"], t0, r["t_created"], r["t_start"], r["t_end"], r["t_killed"], r["pid"]))
        if not ordered:
            raise RuntimeError(f"round {rnd}: every selected client failed")
        self.last_dropped = [c for c in cids if c not in results]
        return ordered

    def alive_actors(self) -> int:
        """Number of ClientActor instances that are not DEAD, read from the GCS actor table (works without
        the dashboard). Killing is asynchronous, so poll briefly before reporting."""
        from ray._private.state import actors
        for _ in range(50):
            n = sum(1 for a in actors().values()
                    if "ClientActor" in a.get("ActorClassName", "") and a.get("State") != "DEAD")
            if n == 0:
                return 0
            time.sleep(0.1)
        return n

    def shutdown(self):
        pass
