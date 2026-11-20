"""Part 2 analysis: per-b learning-rate selection, test evaluation, membership-inference attack.

1. For every noise scale b, the learning rate is chosen from {0.3, 0.1, 0.03, 0.01} by the mean (over seeds) of the
   final *noisy* validation accuracy -- the clients only hold perturbed data, so model selection must not peek at
   clean data. Diverged runs are excluded.
2. The selected runs are evaluated once on the clean held-out test set.
3. Loss-threshold membership inference (Yeom et al., 2018): score = -cross-entropy of the global model. Members are
   the clients' training images, non-members their validation images (same writers -> same distribution, so the
   AUC isolates memorisation). Two attackers: one queries the clean record, one the perturbed record that was
   actually used for training. AUC = 0.5 means no leakage.

  python experiments/part2_analysis.py                 -> results/dp/summary.json
  python experiments/part2_analysis.py dp_fresh dp_clip   (ablations, same procedure)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from experiments.evaluate import evaluate_run
from fl.client import Client, LocalConfig
from fl.data import load_federated, load_raw
from fl.fedavg import load_run
from fl.model import make_model, set_flat

LRS = [0.3, 0.1, 0.03, 0.01, 0.003]


def auc(pos, neg):
    """P(score_member > score_nonmember) via ranks (Mann-Whitney U)."""
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def per_sample_loss(model, x, y):
    return nn.functional.cross_entropy(model(torch.as_tensor(x)), torch.as_tensor(y), reduction="none").numpy()


def mia(run, datas, b, seed):
    model = set_flat(make_model(), run["params"])
    clients = [Client(d, LocalConfig(noise_b=b, seed=seed)) for d in datas]
    ytr = np.concatenate([d.y_train for d in datas]); yv = np.concatenate([d.y_val for d in datas])
    clean_in = -per_sample_loss(model, np.concatenate([d.x_train for d in datas]), ytr)
    clean_out = -per_sample_loss(model, np.concatenate([d.x_val for d in datas]), yv)
    noisy_in = -per_sample_loss(model, np.concatenate([c.x_train for c in clients]), ytr)
    noisy_out = -per_sample_loss(model, np.concatenate([c.x_val for c in clients]), yv)
    return dict(auc_clean_query=auc(clean_in, clean_out), auc_noisy_query=auc(noisy_in, noisy_out))


def main(name="dp"):
    DP = ROOT / "results" / name
    torch.set_num_threads(4)
    bs = sorted({float(p.name.split("_lr")[0][1:]) for p in DP.glob("b*_lr*")})
    _, test = load_raw()
    summary = []
    for b in bs:
        cand = []
        for lr in LRS:
            runs = sorted(DP.glob(f"b{b:g}_lr{lr:g}/s*/run.json"))
            if not runs:
                continue
            hs = [json.loads(r.read_text())["history"] for r in runs]
            div = sum(h["diverged_at_round"] is not None for h in hs)
            key = "val_noisy_acc" if b > 0 else "val_acc"
            score = np.mean([h[key][-1] for h in hs]) if div == 0 else -1.0
            oracle = np.mean([h["val_acc"][-1] for h in hs]) if div == 0 else -1.0
            cand.append(dict(lr=lr, n_seeds=len(hs), diverged=div, sel_score=float(score),
                             clean_val=float(oracle)))
        best = max(cand, key=lambda c: c["sel_score"])
        oracle = max(cand, key=lambda c: c["clean_val"])
        row = dict(b=b, lr=best["lr"], oracle_lr=oracle["lr"], oracle_clean_val=oracle["clean_val"],
                   candidates=cand, seeds=[])
        for rd in sorted(DP.glob(f"b{b:g}_lr{best['lr']:g}/s*")):
            seed = int(rd.name[1:])
            t = evaluate_run(rd, test)
            run = load_run(rd)
            datas, _ = load_federated(seed=seed)
            h = run["history"]
            row["seeds"].append(dict(seed=seed, test_acc=t["test_acc"], train_acc_clean=h["train_acc"][-1],
                                     train_acc_noisy=h.get("train_noisy_acc", h["train_acc"])[-1],
                                     val_acc_clean=h["val_acc"][-1],
                                     val_acc_noisy=h.get("val_noisy_acc", h["val_acc"])[-1],
                                     per_class_test=t["per_class_acc"], **mia(run, datas, b, seed)))
        for k in ["test_acc", "train_acc_clean", "train_acc_noisy", "val_acc_clean", "val_acc_noisy",
                  "auc_clean_query", "auc_noisy_query"]:
            v = [s[k] for s in row["seeds"]]
            row[k] = float(np.mean(v)); row[k + "_std"] = float(np.std(v))
        # diagnostic only: test accuracy if the lr had been chosen on CLEAN validation data (not available to
        # clients) -- measures the cost of privacy-respecting model selection
        orc = [evaluate_run(rd, test)["test_acc"] for rd in sorted(DP.glob(f"b{b:g}_lr{oracle['lr']:g}/s*"))]
        row["oracle_test_acc"] = float(np.mean(orc)); row["oracle_test_acc_std"] = float(np.std(orc))
        summary.append(row)
        print(f"b={b:<5g} lr={best['lr']:<5g} train(noisy) {row['train_acc_noisy']:.3f} train(clean) "
              f"{row['train_acc_clean']:.3f} val(noisy) {row['val_acc_noisy']:.3f} test {row['test_acc']:.3f}"
              f"±{row['test_acc_std']:.3f}  MIA clean {row['auc_clean_query']:.3f} noisy {row['auc_noisy_query']:.3f}"
              f"  (oracle lr {oracle['lr']:g}: clean val {oracle['clean_val']:.3f}, test {row['oracle_test_acc']:.3f})   diverged: {[(c['lr'], c['diverged']) for c in cand if c['diverged']]}", flush=True)
    (DP / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["dp"]):
        print("=====", name)
        main(name)
