"""A federated client: owns its local data (optionally Laplace-perturbed) and runs ClientUpdate of FedAvg.

The same class is used by the sequential simulator and inside the Ray actor, so both executors run exactly
the same local computation (validated in tests/check_ray_equivalence.py).
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import dp
from .data import ClientData
from .model import evaluate, make_model, set_flat, get_flat


@dataclass
class LocalConfig:
    E: int = 1            # local epochs
    B: int = 20           # local batch size; 0 (or >= n) means full batch
    lr: float = 0.05      # local SGD learning rate
    seed: int = 0
    noise_b: float = 0.0  # Laplace scale b of Part 2 (0 = clean data)
    noise_mode: str = "fixed"  # "fixed": perturbed once; "fresh": new noise every local epoch (ablation)
    clip: bool = False    # clip perturbed pixels to [0, 1] (ablation)


def sgd_seed(seed: int, rnd: int, cid: int) -> int:
    return int(np.random.SeedSequence([seed, rnd, cid]).generate_state(1)[0])


class Client:
    def __init__(self, data: ClientData, cfg: LocalConfig):
        self.data, self.cfg, self.cid = data, cfg, data.cid
        self.x_train = dp.perturb(data.x_train, cfg.noise_b, dp.client_noise_rng(cfg.seed, data.cid),
                                  clip=cfg.clip)
        # the client's validation split perturbed with an independent noise stream (privacy-respecting
        # model selection in Part 2); the clean split is kept for reporting
        self.x_val = dp.perturb(data.x_val, cfg.noise_b, dp.client_noise_rng(cfg.seed, data.cid, stream=dp.VAL_STREAM),
                                clip=cfg.clip)
        self.model = make_model()

    @property
    def n(self) -> int:
        return self.data.n_train

    def _epoch_data(self, rnd: int, epoch: int) -> np.ndarray:
        if self.cfg.noise_mode == "fresh" and self.cfg.noise_b > 0:
            rng = dp.client_noise_rng(self.cfg.seed, self.cid, epoch=rnd * 10_000 + epoch)
            return dp.perturb(self.data.x_train, self.cfg.noise_b, rng, clip=self.cfg.clip)
        return self.x_train

    def local_update(self, global_flat: np.ndarray, rnd: int, trace: bool = False) -> dict:
        """ClientUpdate(k, w): E epochs of minibatch SGD from the global weights on the local train split.
        Returns the new weights, the sample count n_k used by the server for weighting, and diagnostics."""
        cfg = self.cfg
        model = set_flat(self.model, global_flat)
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
        g = torch.Generator().manual_seed(sgd_seed(cfg.seed, rnd, self.cid))
        n = self.n
        B = n if (cfg.B <= 0 or cfg.B >= n) else cfg.B   # edge case: batch larger than the local dataset
        y = torch.as_tensor(self.data.y_train)
        loss_before = evaluate(model, self.x_train, self.data.y_train)[0] / n
        steps, step_losses = 0, []
        for e in range(cfg.E):
            x = torch.as_tensor(self._epoch_data(rnd, e))
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, B):          # last, smaller batch is kept (no sample is dropped)
                idx = perm[i:i + B]
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
                loss.backward()
                opt.step()
                steps += 1
                if trace:
                    step_losses.append(loss.item())
        new = get_flat(model)
        if not np.all(np.isfinite(new)):
            raise FloatingPointError(f"client {self.cid}: non-finite weights after local update")
        loss_after = evaluate(model, self.x_train, self.data.y_train)[0] / n
        out = dict(cid=self.cid, n=n, params=new, steps=steps, loss_before=loss_before,
                   loss_after=loss_after, update_norm=float(np.linalg.norm(new - global_flat)))
        if trace:
            out["step_losses"] = step_losses
        return out
