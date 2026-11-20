"""Centralised baseline (validation experiment T9): the same MLP trained with minibatch SGD on the pooled
training splits of all clients (what FedAvg would reach if data could be centralised). The epoch with the best
pooled validation accuracy is selected; test accuracy is reported for that epoch only.

  python experiments/centralized.py --seeds 0 1 2
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn

from fl.data import load_federated
from fl.model import make_model, evaluate, get_flat, set_flat


def run(seed, epochs, lr, B):
    datas, (xt, yt) = load_federated(seed=seed)
    X = torch.as_tensor(np.concatenate([d.x_train for d in datas])); Y = torch.as_tensor(np.concatenate([d.y_train for d in datas]))
    xv = np.concatenate([d.x_val for d in datas]); yv = np.concatenate([d.y_val for d in datas])
    model = make_model(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = dict(epoch=[], train_acc=[], val_acc=[], val_loss=[])
    best = (-1, None, -1)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(Y), generator=g)
        for i in range(0, len(Y), B):
            idx = perm[i:i + B]
            opt.zero_grad(); nn.functional.cross_entropy(model(X[idx]), Y[idx]).backward(); opt.step()
        _, ta, tn = evaluate(model, X.numpy(), Y.numpy()); vl, va, vn = evaluate(model, xv, yv)
        hist["epoch"].append(ep); hist["train_acc"].append(ta / tn); hist["val_acc"].append(va / vn)
        hist["val_loss"].append(vl / vn)
        if va / vn > best[0]:
            best = (va / vn, get_flat(model), ep)
    set_flat(model, best[1])
    tl, ta, tn = evaluate(model, xt, yt)   # test used once, for the selected epoch
    return dict(seed=seed, best_epoch=best[2], best_val_acc=best[0], test_acc=ta / tn, history=hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--B", type=int, default=20)
    a = p.parse_args()
    torch.set_num_threads(1)
    res = [run(s, a.epochs, a.lr, a.B) for s in a.seeds]
    out = ROOT / "results" / "centralized"; out.mkdir(parents=True, exist_ok=True)
    (out / "centralized.json").write_text(json.dumps(dict(config=vars(a), runs=res), indent=1))
    for r in res:
        print(f"seed {r['seed']}: best epoch {r['best_epoch']}, val {r['best_val_acc']:.4f}, test {r['test_acc']:.4f}, "
              f"train@best {r['history']['train_acc'][r['best_epoch'] - 1]:.4f}")
