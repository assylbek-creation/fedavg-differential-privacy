"""Validation experiments for the FedAvg implementation (Part 1.1).

  python tests/check_fedavg.py            # all tests
  python tests/check_fedavg.py t1 t4      # a subset

T1  FedSGD equivalence. With every client selected, E = 1 and full-batch local GD, one FedAvg round is
    *mathematically* one centralised gradient step on the pooled data (sum_k n_k/n * grad_k = grad).
    Prediction: max |w_fedavg - w_central| ~ float32 round-off over 30 rounds; the "uniform averaging"
    mutant must deviate by orders of magnitude more.
T2  Client drift. Same setting but E local GD steps per round, compared with E centralised steps per round.
    Prediction: deviation = 0 at E = 1, grows with E, and is much smaller when the same data is dealt IID.
T3  Single client. K = 1: FedAvg over R rounds x E epochs must be bit-identical to an independent plain
    minibatch-SGD loop over R*E epochs written separately here (same shuffling seeds).
T4  Determinism / seeds. Same seed -> bit-identical history and weights; another seed -> different.
T5  Client sampling. m = round(C*K) distinct clients per round; over 3000 rounds every client is selected
    with probability m/K (chi-square test) and C*K < 1 edge cases.
T6  Random labels. Labels are permuted inside each client's training split. Prediction: validation accuracy
    stays near the majority-class rate (~6%) while training accuracy rises above it (memorisation) -- the
    metric pipeline does not leak label information from validation data.
T7  Data isolation. Train/val/test disjointness at the index level, duplicate images between train and test.
T8  First 10 rounds traced: selected clients, weights n_k/sum n, local loss before/after, update norms,
    server aggregate recomputed independently, global train loss per round.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn

from fl.client import LocalConfig, sgd_seed
from fl.data import ClientData, load_federated, load_raw
from fl.fedavg import FLConfig, run_fedavg, aggregate, n_per_round
from fl.model import make_model, get_flat, set_flat, evaluate

OUT = ROOT / "results" / "tests"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(json.dumps(obj, indent=1, default=float)[:3000])


def central_gd(datas, w0, lr, steps):
    """Independent centralised full-batch gradient descent on the pooled training data."""
    X = torch.as_tensor(np.concatenate([d.x_train for d in datas]))
    Y = torch.as_tensor(np.concatenate([d.y_train for d in datas]))
    model = set_flat(make_model(), w0)
    for _ in range(steps):
        model.zero_grad()
        nn.functional.cross_entropy(model(X), Y).backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= lr * p.grad
    return get_flat(model)


def t1():
    datas, _ = load_federated(seed=0)
    lr, R = 0.1, 30
    w0 = get_flat(make_model(0))
    res = {}
    for weighting in ["n", "uniform"]:
        cfg = FLConfig(rounds=R, C=1.0, local=LocalConfig(E=1, B=0, lr=lr, seed=0), weighting=weighting,
                       eval_every=R)
        out = run_fedavg(cfg, datas, verbose=False, init_flat=w0)
        wc = central_gd(datas, w0, lr, R)
        res[weighting] = dict(max_abs_diff=float(np.abs(out["params"] - wc).max()),
                              rel_diff=float(np.linalg.norm(out["params"] - wc) / np.linalg.norm(wc - w0)))
    # per-round curve for the correct weighting
    per_round = []
    w_f = w0.copy()
    for r in range(1, 11):
        cfg = FLConfig(rounds=1, C=1.0, local=LocalConfig(E=1, B=0, lr=lr, seed=0), eval_every=1)
        w_f = run_fedavg(cfg, datas, verbose=False, init_flat=w_f)["params"]
        per_round.append(float(np.abs(w_f - central_gd(datas, w0, lr, r)).max()))
    res["n"]["per_round_max_abs_diff"] = per_round
    ok = res["n"]["max_abs_diff"] < 1e-4 and res["uniform"]["max_abs_diff"] > 100 * res["n"]["max_abs_diff"]
    # regression for the aliasing bug: a local update must not modify the server's weight vector
    from fl.client import Client
    w = w0.copy()
    Client(datas[0], LocalConfig(E=1, B=20, lr=lr)).local_update(w, 1)
    res["global_vector_untouched_by_client"] = bool(np.array_equal(w, w0))
    res["PASS"] = bool(ok and res["global_vector_untouched_by_client"])
    save("t1_fedsgd_equivalence", res)


def t2():
    lr, R = 0.1, 20
    res = {}
    for iid in [False, True]:
        datas, _ = load_federated(seed=0, iid=iid)
        w0 = get_flat(make_model(0))
        rows = []
        for E in [1, 2, 5, 10, 20]:
            cfg = FLConfig(rounds=R, C=1.0, local=LocalConfig(E=E, B=0, lr=lr, seed=0), eval_every=R)
            wf = run_fedavg(cfg, datas, verbose=False, init_flat=w0)["params"]
            wc = central_gd(datas, w0, lr, R * E)
            rows.append(dict(E=E, rel_dev=float(np.linalg.norm(wf - wc) / np.linalg.norm(wc - w0))))
        res["iid" if iid else "non_iid"] = rows
    ni = [r["rel_dev"] for r in res["non_iid"]]; ii = [r["rel_dev"] for r in res["iid"]]
    res["PASS"] = bool(ni[0] < 1e-4 and all(np.diff(ni) > 0) and all(a > b for a, b in zip(ni[1:], ii[1:])))
    save("t2_client_drift", res)


def t3():
    datas, _ = load_federated(seed=0)
    d = datas[7]
    E, B, lr, R = 2, 16, 0.1, 5
    cfg = FLConfig(rounds=R, C=1.0, local=LocalConfig(E=E, B=B, lr=lr, seed=3), eval_every=R)
    w0 = get_flat(make_model(0))
    wf = run_fedavg(cfg, [ClientData(0, d.x_train, d.y_train, d.x_val, d.y_val)], verbose=False,
                    init_flat=w0)["params"]
    # independent loop
    model = set_flat(make_model(), w0)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    X, Y = torch.as_tensor(d.x_train), torch.as_tensor(d.y_train)
    n = len(Y)
    for r in range(1, R + 1):
        g = torch.Generator().manual_seed(sgd_seed(3, r, 0))
        for _ in range(E):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, B):
                idx = perm[i:i + B]
                opt.zero_grad()
                nn.functional.cross_entropy(model(X[idx]), Y[idx]).backward()
                opt.step()
    wr = get_flat(model)
    res = dict(n=n, last_batch=n % B, max_abs_diff=float(np.abs(wf - wr).max()),
               PASS=bool(np.array_equal(wf, wr)))
    save("t3_single_client", res)


def t4():
    datas, _ = load_federated(seed=0)
    runs = []
    for seed in [0, 0, 1]:
        ds, _ = load_federated(seed=seed)
        cfg = FLConfig(rounds=15, C=0.1, local=LocalConfig(E=2, B=20, lr=0.1, seed=seed))
        runs.append(run_fedavg(cfg, ds, verbose=False))
    same = np.array_equal(runs[0]["params"], runs[1]["params"]) and \
        runs[0]["history"]["val_acc"] == runs[1]["history"]["val_acc"]
    diff = float(np.abs(runs[0]["params"] - runs[2]["params"]).max())
    res = dict(same_seed_identical=bool(same), other_seed_max_diff=diff,
               val_acc_seed0=runs[0]["history"]["val_acc"][-1], val_acc_seed1=runs[2]["history"]["val_acc"][-1],
               PASS=bool(same and diff > 1e-3))
    save("t4_determinism", res)


def t5():
    K = 100
    cases = {}
    for C in [0.001, 0.004, 0.006, 0.01, 0.05, 0.1, 1.0, 2.0]:
        cases[str(C)] = n_per_round(FLConfig(C=C), K)
    R, m = 3000, 10
    rng = np.random.default_rng([0, 1])
    counts = np.zeros(K)
    distinct = True
    for _ in range(R):
        s = rng.choice(K, size=m, replace=False)
        distinct &= len(set(s)) == m
        counts[s] += 1
    from scipy.stats import chisquare
    chi = chisquare(counts)
    res = dict(m_for_C=cases, distinct_every_round=bool(distinct), expected=R * m / K,
               min_count=int(counts.min()), max_count=int(counts.max()), chi2_p=float(chi.pvalue),
               PASS=bool(distinct and chi.pvalue > 0.01 and cases["0.001"] == 1 and cases["2.0"] == K))
    save("t5_sampling", res)


def t6():
    datas, _ = load_federated(seed=0)
    rng = np.random.default_rng(123)
    shuffled = [ClientData(d.cid, d.x_train, rng.permutation(d.y_train), d.x_val, d.y_val) for d in datas]
    cfg = FLConfig(rounds=300, C=0.1, local=LocalConfig(E=20, B=20, lr=0.1, seed=0), eval_every=10)
    out = run_fedavg(cfg, shuffled, verbose=False)
    yv = np.concatenate([d.y_val for d in datas]); yt = np.concatenate([d.y_train for d in datas])
    maj = np.bincount(yv).max() / len(yv)
    h = out["history"]
    res = dict(majority_val_rate=float(maj), final_val_acc=h["val_acc"][-1],
               max_val_acc=max(h["val_acc"]), final_train_acc_on_shuffled=None, history=h)
    # training accuracy on the *shuffled* labels (what the model was fit to)
    m = set_flat(make_model(), out["params"])
    L = A = N = 0
    for d in shuffled:
        l, a, n = evaluate(m, d.x_train, d.y_train); A += a; N += n
    res["final_train_acc_on_shuffled"] = A / N
    res["PASS"] = bool(res["max_val_acc"] < maj + 0.03)
    save("t6_random_labels", {k: v for k, v in res.items() if k != "history"} |
         dict(val_acc=h["val_acc"], eval_round=h["eval_round"]))


def t7():
    raw, (xt, yt) = load_raw()
    datas, _ = load_federated(seed=0)
    hashes = lambda X: [hash(r.tobytes()) for r in X]
    overlap_tv = 0
    for d in datas:
        overlap_tv += len(set(hashes(d.x_train)) & set(hashes(d.x_val)))
    tr_h = {}
    for d in datas:
        for h, y in zip(hashes(np.concatenate([d.x_train, d.x_val])), np.concatenate([d.y_train, d.y_val])):
            tr_h.setdefault(h, set()).add(int(y))
    dup = [(i, int(yt[i])) for i, h in enumerate(hashes(xt)) if h in tr_h]
    ink = [float(xt[i].sum()) for i, _ in dup]
    same_label = sum(1 for (i, y), h in zip(dup, [hashes(xt[[i]])[0] for i, _ in dup]) if y in tr_h[h])
    sizes = [(d.n_train, d.n_val) for d in datas]
    res = dict(n_train=int(sum(s[0] for s in sizes)), n_val=int(sum(s[1] for s in sizes)), n_test=len(yt),
               min_client_train_val=min(sizes), val_frac=float(sum(s[1] for s in sizes) /
                                                               sum(s[0] + s[1] for s in sizes)),
               identical_train_val_images_within_client=overlap_tv, test_images_identical_to_train=len(dup),
               dup_same_label=same_label, dup_ink_sum=ink, dup_labels=[y for _, y in dup])
    save("t7_data_isolation", res)


def t8():
    datas, _ = load_federated(seed=0)
    cfg = FLConfig(rounds=10, C=0.1, local=LocalConfig(E=5, B=20, lr=0.1, seed=0))
    out = run_fedavg(cfg, datas, verbose=False, trace_rounds=10)
    rows = []
    for tr in out["traces"]:
        cl = tr["clients"]
        n = np.array([c["n"] for c in cl], float)
        manual = sum(ni / n.sum() * c["params"].astype(np.float64) for ni, c in zip(n, cl))
        rows.append(dict(round=tr["round"], clients=[c["cid"] for c in cl], weights=list(np.round(n / n.sum(), 4)),
                         loss_before=[round(c["loss_before"], 3) for c in cl],
                         loss_after=[round(c["loss_after"], 3) for c in cl],
                         update_norm=[round(c["update_norm"], 3) for c in cl],
                         global_step=float(np.linalg.norm(tr["w_after"] - tr["w_before"])),
                         agg_err=float(np.abs(manual - tr["w_after"]).max()),
                         global_train_loss=out["history"]["train_loss"][tr["round"]]))
    h = out["history"]
    res = dict(rows=rows, train_loss_r0=h["train_loss"][0],
               PASS=bool(all(r["agg_err"] < 1e-6 for r in rows) and
                         all(all(a < b for a, b in zip(r["loss_after"], r["loss_before"])) for r in rows)))
    save("t8_first_rounds", res)
    for r in rows:
        print(r["round"], r["clients"], "w", r["weights"], "\n   before", r["loss_before"], "\n   after ",
              r["loss_after"], "\n   |dw_k|", r["update_norm"], f"|dw|={r['global_step']:.3f}",
              f"global train loss={r['global_train_loss']:.3f}")


TESTS = dict(t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6, t7=t7, t8=t8)

if __name__ == "__main__":
    for name in (sys.argv[1:] or TESTS):
        print(f"===== {name}: {TESTS[name].__doc__ or ''}")
        TESTS[name]()
