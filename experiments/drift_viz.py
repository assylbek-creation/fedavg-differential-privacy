"""Non-standard plot (Part 1): client drift in weight space.

For E = 1 and E = 20 (non-IID, and E = 20 with the same data dealt IID) we trace the first R rounds: the global
weights w_t and every selected client's local result w_t^k. All vectors are projected onto the first two
principal components of their union. Each round is drawn as a "fan": spokes from w_t to the clients' models,
with the server's average w_{t+1} at their (weighted) centre.

Quantitative companion: update coherence  rho_t = ||sum_k p_k (w_t^k - w_t)|| / sum_k p_k ||w_t^k - w_t||.
rho = 1 if all clients move in the same direction, ~1/sqrt(m) if their updates are orthogonal. Prediction: rho
decreases with E (local models drift towards their own optimum) and is higher with IID data.

  python experiments/drift_viz.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fl.client import LocalConfig
from fl.data import load_federated
from fl.fedavg import FLConfig, run_fedavg

R = 25
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)


def trace(E, iid):
    datas, _ = load_federated(seed=0, iid=iid)
    cfg = FLConfig(rounds=R, C=0.1, local=LocalConfig(E=E, B=20, lr=0.3, seed=0), eval_every=R)
    out = run_fedavg(cfg, datas, verbose=False, trace_rounds=R)
    rho, spread = [], []
    for tr in out["traces"]:
        n = np.array([c["n"] for c in tr["clients"]], float); p = n / n.sum()
        D = np.stack([c["params"] - tr["w_before"] for c in tr["clients"]])
        rho.append(float(np.linalg.norm(p @ D) / (p @ np.linalg.norm(D, axis=1))))
        spread.append(float(np.mean(np.linalg.norm(D - p @ D, axis=1))))
    return out["traces"], rho, spread


def main():
    torch.set_num_threads(1)
    setups = [("E = 1 (non-IID)", 1, False), ("E = 20 (non-IID)", 20, False), ("E = 20 (IID redeal)", 20, True)]
    res = {name: trace(E, iid) for name, E, iid in setups}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.1]))
    cmap = plt.get_cmap("viridis")
    for ax, (name, _, _) in zip(axes[:3], setups):
        traces = res[name][0]
        V = np.concatenate([np.stack([t["w_before"]] + [c["params"] for c in t["clients"]]) for t in traces]
                           + [traces[-1]["w_after"][None]])
        mu = V.mean(0)
        _, _, Vt = np.linalg.svd(V - mu, full_matrices=False)
        P = lambda w: (w - mu) @ Vt[:2].T
        for i, t in enumerate(traces):
            col = cmap(i / (R - 1))
            g0 = P(t["w_before"]); g1 = P(t["w_after"])
            for c in t["clients"]:
                ck = P(c["params"])
                ax.plot([g0[0], ck[0]], [g0[1], ck[1]], color=col, lw=0.6, alpha=0.6)
                ax.scatter(*ck, color=col, s=8)
            ax.annotate("", xy=g1, xytext=g0, arrowprops=dict(arrowstyle="->", color="crimson", lw=1.6))
        ax.scatter(*P(traces[0]["w_before"]), marker="*", s=180, color="k", zorder=5, label="initial $w_0$")
        ax.set_title(f"{name}\nspokes: $w_t \\to w_t^k$, red: $w_t \\to w_{{t+1}}$")
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.legend(loc="best", fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, R)); fig.colorbar(sm, ax=axes[2], label="round")
    ax = axes[3]
    for name, _, _ in setups:
        ax.plot(range(1, R + 1), res[name][1], marker="o", ms=3, label=name)
    ax.axhline(1 / np.sqrt(10), ls="--", color="gray", label="orthogonal updates ($1/\\sqrt{m}$)")
    ax.set_xlabel("communication round"); ax.set_ylabel("update coherence $\\rho_t$"); ax.set_ylim(0, 1)
    ax.set_title("coherence of client updates"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "p1_client_drift_pca.png", dpi=150)
    summary = {name: dict(mean_rho=float(np.mean(r[1])), mean_rho_last10=float(np.mean(r[1][-10:])),
                          mean_spread=float(np.mean(r[2]))) for name, r in res.items()}
    (ROOT / "results" / "tests" / "t10_client_drift_coherence.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
