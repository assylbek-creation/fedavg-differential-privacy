"""Final evaluation of trained runs on the held-out test set (the only place where test data is read).

  python experiments/evaluate.py results/final/C0.1_E10/s0 [more run dirs ...]
Writes <run>/test.json with test loss/accuracy and per-class test accuracy.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from fl.data import load_raw, N_CLASSES
from fl.fedavg import load_run
from fl.model import evaluate, make_model, set_flat, predict


def evaluate_run(run_dir, test=None):
    if test is None:
        _, test = load_raw()
    x, y = test
    run = load_run(run_dir)
    model = set_flat(make_model(), run["params"])
    l, a, n = evaluate(model, x, y)
    pred = predict(model, x)
    per_class = [float((pred[y == c] == c).mean()) if (y == c).any() else None for c in range(N_CLASSES)]
    res = dict(test_loss=l / n, test_acc=a / n, n_test=n, per_class_acc=per_class,
               final_train_acc=run["history"]["train_acc"][-1], final_val_acc=run["history"]["val_acc"][-1])
    if "train_noisy_acc" in run["history"]:
        res["final_train_noisy_acc"] = run["history"]["train_noisy_acc"][-1]
    Path(run_dir, "test.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    _, test = load_raw()
    for d in sys.argv[1:]:
        r = evaluate_run(d, test)
        print(f"{d}: test acc {r['test_acc']:.4f}  (train {r['final_train_acc']:.4f}, val {r['final_val_acc']:.4f})")
