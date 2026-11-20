"""Validation of the Laplace input perturbation (Part 2).

  python tests/check_dp.py            # d1 d2 d3
D1  The noise the clients actually add (X' - X on real client data) is Laplace(0, b): mean 0, variance 2b^2,
    E|eps| = b, Kolmogorov-Smirnov test against the Laplace CDF, independence between pixels (correlation of
    neighbouring pixels ~ 0), and the same noise in every round (fixed perturbed dataset).
D2  b = 0 is an exact no-op: a FedAvg run with noise_b = 0 is bit-identical to the clean Part-1 run.
    Small-b sensitivity: #ReLU on/off flips ~ b and weight deviation after one round ~ b^0.5 (see d2()).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy import stats

from fl.client import Client, LocalConfig
from fl.data import load_federated
from fl.fedavg import FLConfig, run_fedavg

OUT = ROOT / "results" / "tests"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(json.dumps(obj, indent=1, default=float)[:3000])


def d1():
    datas, _ = load_federated(seed=0)
    rows = []
    for b in [0.05, 0.3, 1.0, 3.0]:
        eps = []
        for d in datas[:20]:
            c1 = Client(d, LocalConfig(noise_b=b, seed=0))
            c2 = Client(d, LocalConfig(noise_b=b, seed=0))       # re-created actor in a later round
            assert np.array_equal(c1.x_train, c2.x_train), "perturbed dataset must be identical across rounds"
            eps.append(c1.x_train - d.x_train)
        e = np.concatenate([x.ravel() for x in eps]).astype(np.float64)
        img = np.concatenate(eps).reshape(-1, 28, 28)
        corr = np.corrcoef(img[:, :, :-1].ravel(), img[:, :, 1:].ravel())[0, 1]
        # KS on 20 disjoint chunks of 100k draws: under H0 the p-values are U(0,1), so ~5% fall below 0.05
        ps = [stats.kstest(e[i * 100_000:(i + 1) * 100_000], stats.laplace(0, b).cdf).pvalue for i in range(20)]
        rows.append(dict(b=b, n=e.size, mean=e.mean(), var=e.var(), var_theory=2 * b * b,
                         mean_abs=np.abs(e).mean(), ks_median_p=float(np.median(ps)),
                         ks_frac_p_below_0_05=float(np.mean(np.array(ps) < 0.05)),
                         ks_uniformity_of_p=float(stats.kstest(ps, "uniform").pvalue), neighbour_corr=corr))
    other = Client(datas[0], LocalConfig(noise_b=0.3, seed=1)).x_train - datas[0].x_train
    same = Client(datas[0], LocalConfig(noise_b=0.3, seed=0)).x_train - datas[0].x_train
    other_client = Client(datas[1], LocalConfig(noise_b=0.3, seed=0)).x_train[:10] - datas[1].x_train[:10]
    res = dict(rows=rows, seed_changes_noise=bool(not np.array_equal(other, same)),
               clients_noise_differs=bool(not np.allclose(other_client, same[:10])))
    res["PASS"] = bool(all(abs(r["var"] / r["var_theory"] - 1) < 0.02 and r["ks_uniformity_of_p"] > 0.01 and abs(r["neighbour_corr"]) < 0.01
                           for r in rows) and res["seed_changes_noise"])
    save("d1_noise_distribution", res)


def d2():
    datas, _ = load_federated(seed=0)
    base = dict(rounds=30, C=0.1, eval_every=30)
    clean = run_fedavg(FLConfig(local=LocalConfig(E=5, B=20, lr=0.3), **base), datas, verbose=False)
    zero = run_fedavg(FLConfig(local=LocalConfig(E=5, B=20, lr=0.3, noise_b=0.0), **base), datas, verbose=False)
    # Sensitivity to small b, after ONE round of full-batch GD (B = 0, E = 1) from the same w0.
    # Prediction: the pre-activations move by O(b), so the number of ReLU units whose on/off state flips is
    # proportional to b (slope 1 on log-log) and exactly 0 when b * max|W1 row|_1 is below the smallest
    # |pre-activation|. Each flip changes a per-sample gradient by O(1) with a random sign, so the weight
    # deviation scales like sqrt(#flips) ~ b^0.5 rather than b (the network is not differentiable at the kink).
    from fl.model import make_model
    from fl import dp as dpm
    one = dict(rounds=1, C=0.1, eval_every=1)
    loc = lambda b: LocalConfig(E=1, B=0, lr=0.3, noise_b=b)
    w_clean = run_fedavg(FLConfig(local=loc(0.0), **one), datas, verbose=False)["params"]
    bs = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    devs = [float(np.linalg.norm(run_fedavg(FLConfig(local=loc(b), **one), datas, verbose=False)["params"] - w_clean))
            for b in bs]
    m0 = make_model(0); W, c = m0[0].weight.detach().numpy(), m0[0].bias.detach().numpy()
    sel = np.random.default_rng([0, 1]).choice(len(datas), size=10, replace=False)   # round-1 clients
    flips = []
    for b in bs:
        f = 0
        for d in [datas[i] for i in sel]:
            x = d.x_train; xp = dpm.perturb(x, b, dpm.client_noise_rng(0, d.cid))
            f += int(((x @ W.T + c > 0) != (xp @ W.T + c > 0)).sum())
        flips.append(f)
    lb, ld, lf = np.log10(bs), np.log10(devs), np.log10(np.maximum(flips, 1))
    # power-law regime: enough flips to average over, and b small enough for the first-order picture
    k = [i for i, (f, b) in enumerate(zip(flips, bs)) if f >= 10 and b <= 1e-2]
    slope_flips = float(np.polyfit(lb[k], lf[k], 1)[0]); slope_dev = float(np.polyfit(lb[k], ld[k], 1)[0])
    res = dict(b0_bit_identical=bool(np.array_equal(clean["params"], zero["params"])),
               val_acc_30_rounds=dict(clean=clean["history"]["val_acc"][-1], b0=zero["history"]["val_acc"][-1]),
               b=bs, relu_flips=flips, weight_deviation=devs, slope_flips_vs_b=slope_flips,
               slope_deviation_vs_b=slope_dev)
    res["PASS"] = bool(res["b0_bit_identical"] and abs(slope_flips - 1) < 0.15 and abs(slope_dev - 0.5) < 0.15)
    save("d2_zero_noise", res)


def d3():
    """Clipping ablation explained: for a background pixel (x = 0) clipping keeps only the positive half of the
    noise, so E[clip(eps, 0, 1)] = b/2 * (1 - exp(-1/b)) > 0 -- clipping is post-processing (privacy unchanged)
    but turns zero-mean noise into a systematic brightening of the background and a loss of contrast."""
    from fl import dp as dpm
    datas, _ = load_federated(seed=0)
    x = np.concatenate([d.x_train for d in datas[:20]]); bg = x == 0; ink = x > 0.5
    rows = []
    for b in [0.05, 0.1, 0.3, 0.5, 1.0, 3.0]:
        xc = dpm.perturb(x, b, np.random.default_rng(0), clip=True)
        xn = dpm.perturb(x, b, np.random.default_rng(0))
        rows.append(dict(b=b, bg_mean_clipped=float(xc[bg].mean()), bg_mean_pred=b / 2 * (1 - np.exp(-1 / b)),
                         bg_mean_unclipped=float(xn[bg].mean()), contrast_clean=float(x[ink].mean() - x[bg].mean()),
                         contrast_clipped=float(xc[ink].mean() - xc[bg].mean()),
                         contrast_unclipped=float(xn[ink].mean() - xn[bg].mean())))
    res = dict(rows=rows, PASS=bool(all(abs(r["bg_mean_clipped"] - r["bg_mean_pred"]) < 0.005 for r in rows)))
    save("d3_clipping_bias", res)


TESTS = dict(d1=d1, d2=d2, d3=d3)
if __name__ == "__main__":
    for n in (sys.argv[1:] or TESTS):
        print("=====", n); TESTS[n]()
