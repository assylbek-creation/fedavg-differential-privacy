"""All report figures -> report/figures/. Run after the experiments (see README):

  python experiments/plots.py            # every figure whose inputs exist
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fl.data import CLASS_NAMES, N_CLASSES, load_raw, load_federated

R = ROOT / "results"
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 150,
                     "savefig.bbox": "tight"})
GROUP_COLORS = ["#1f77b4"] * 10 + ["#d62728"] * 26 + ["#2ca02c"] * 26


def jl(p):
    return json.loads(Path(p).read_text())


def runs(pattern):
    return [jl(f) for f in sorted(glob.glob(str(R / pattern / "run.json")))]


def mean_curve(rs, key):
    x = np.array(rs[0]["history"]["eval_round"])
    Y = np.array([r["history"][key] for r in rs])
    return x, Y.mean(0), Y.std(0)


def band(ax, rs, key, label, **kw):
    x, m, s = mean_curve(rs, key)
    line, = ax.plot(x, m, label=label, **kw)
    ax.fill_between(x, m - s, m + s, color=line.get_color(), alpha=0.2)
    return line


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- Part 1.1
def fig_data():
    raw, (xt, yt) = load_raw()
    ys = [y for _, y in raw]
    allc = np.bincount(np.concatenate(ys), minlength=N_CLASSES)
    sizes = np.array([len(y) for y in ys]); ncls = np.array([len(np.unique(y)) for y in ys])
    pick = [int(np.argmin(sizes)), int(np.argmax(sizes)), int(np.argsort(sizes)[50]), int(np.argmin(ncls)),
            int(np.argmax(ncls))]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.3, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.bar(range(N_CLASSES), allc / allc.sum(), color=GROUP_COLORS)
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(CLASS_NAMES, fontsize=7)
    ax.set_ylabel("fraction of samples")
    ax.set_title(f"All 100 clients: {allc.sum()} training images. Digits {allc[:10].sum() / allc.sum():.1%} (blue), "
                 f"upper case {allc[10:36].sum() / allc.sum():.1%} (red), lower case {allc[36:].sum() / allc.sum():.1%} "
                 f"(green); majority class '{CLASS_NAMES[allc.argmax()]}' = {allc.max() / allc.sum():.1%}")
    ax = fig.add_subplot(gs[1, :])
    M = np.array([np.bincount(ys[c], minlength=N_CLASSES) / len(ys[c]) for c in pick])
    im = ax.imshow(M, aspect="auto", cmap="magma_r")
    ax.set_yticks(range(5)); ax.set_yticklabels([f"client {c} (n={sizes[c]}, {ncls[c]} classes)" for c in pick])
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(CLASS_NAMES, fontsize=7)
    fig.colorbar(im, ax=ax, label="fraction of the client's samples", pad=0.01)
    ax.set_title("Class distribution of 5 clients (smallest, largest, median size, fewest / most classes)")
    ax = fig.add_subplot(gs[2, 0]); ax.hist(sizes, bins=20, color="gray"); ax.set_xlabel("samples per client")
    ax.set_ylabel("clients"); ax.set_title(f"client sizes: {sizes.min()}–{sizes.max()}, median {np.median(sizes):.0f}")
    ax = fig.add_subplot(gs[2, 1]); ax.hist(ncls, bins=15, color="gray"); ax.set_xlabel("distinct classes per client")
    ax.set_title("label coverage per client")
    ax = fig.add_subplot(gs[2, 2])
    grp = np.array([[np.mean(y < 10), np.mean((y >= 10) & (y < 36)), np.mean(y >= 36)] for y in ys])
    order = np.argsort(grp[:, 0])
    ax.stackplot(range(100), grp[order].T, colors=["#1f77b4", "#d62728", "#2ca02c"],
                 labels=["digits", "upper", "lower"])
    ax.set_xlabel("client (sorted by digit share)"); ax.set_ylabel("share"); ax.set_title("digit/letter mix per client")
    ax.legend(fontsize=8, loc="upper left"); ax.set_xlim(0, 99); ax.set_ylim(0, 1)
    fig.tight_layout(); save(fig, "p1_data.png")
    return dict(pick=pick, sizes=[int(sizes[c]) for c in pick])


def fig_main_curves():
    rs = runs("grid/C0.1_E5/s*")
    cen = jl(R / "centralized" / "centralized.json")
    cv = np.mean([r["best_val_acc"] for r in cen["runs"]])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k in zip(axes, ["loss", "acc"]):
        band(ax, rs, f"train_{k}", "train (all clients, 80%)")
        band(ax, rs, f"val_{k}", "validation (all clients, 20%)")
        ax.set_xlabel("communication round"); ax.set_ylabel("cross-entropy" if k == "loss" else "accuracy")
    axes[1].axhline(cv, ls="--", color="k", lw=1, label=f"centralised SGD, best val ({cv:.3f})")
    axes[1].axhline(0.0607, ls=":", color="gray", label="majority class (6.1%)")
    axes[0].set_title("FedAvg C=0.1 (10 clients/round), E=5, B=20, lr=0.3: loss")
    axes[1].set_title("accuracy (mean ± std over 3 seeds)")
    for ax in axes: ax.legend(fontsize=8)
    axes[1].set_ylim(0, 1)
    save(fig, "p1_curves.png")


def fig_grid():
    Cs, Es = [0.01, 0.02, 0.05, 0.1], [1, 5, 10, 20]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for E in Es:
        band(axes[0, 0], runs(f"grid/C0.1_E{E}/s*"), "val_acc", f"E={E}")
    axes[0, 0].set_title("validation accuracy, C = 0.1, varying E"); axes[0, 0].set_ylim(0.4, 0.85)
    for C in Cs:
        band(axes[0, 1], runs(f"grid/C{C}_E5/s*"), "val_acc", f"C={C} (m={max(1, round(C * 100))})")
    axes[0, 1].set_title("validation accuracy, E = 5, varying C"); axes[0, 1].set_ylim(0.4, 0.85)
    for E in Es:
        band(axes[0, 2], runs(f"grid/C0.1_E{E}/s*"), "train_acc", f"E={E}")
    axes[0, 2].set_title("training accuracy, C = 0.1, varying E"); axes[0, 2].set_ylim(0.4, 0.95)
    for ax in axes[0]: ax.set_xlabel("communication round"); ax.legend(fontsize=8)
    stats = {}
    for C in Cs:
        for E in Es:
            rs = runs(f"grid/C{C}_E{E}/s*")
            va = [np.mean(r["history"]["val_acc"][-10:]) for r in rs]
            ta = [np.mean(r["history"]["train_acc"][-10:]) for r in rs]
            r75 = [next((t for t, v in zip(r["history"]["eval_round"], r["history"]["val_acc"]) if v >= 0.75), np.nan)
                   for r in rs]
            stats[(C, E)] = (np.mean(ta), np.mean(va), np.std(va), np.nanmean(r75))
    for ax, idx, title, fmt, cmap in [(axes[1, 0], 1, "final val accuracy (mean of last 10 evals, 3 seeds)", "{:.3f}", "viridis"),
                                      (axes[1, 1], 0, "final train accuracy", "{:.3f}", "viridis"),
                                      (axes[1, 2], 3, "rounds until val accuracy ≥ 75%", "{:.0f}", "magma_r")]:
        M = np.array([[stats[(C, E)][idx] for E in Es] for C in Cs])
        im = ax.imshow(M, cmap=cmap, aspect="auto")
        for i in range(len(Cs)):
            for j in range(len(Es)):
                txt = fmt.format(M[i, j]) + (f"\n±{stats[(Cs[i], Es[j])][2]:.3f}" if idx == 1 else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="w" if (M[i, j] < np.nanmean(M)) == (cmap == "viridis") else "k")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"E={e}" for e in Es])
        ax.set_yticks(range(4)); ax.set_yticklabels([f"C={c}" for c in Cs]); ax.set_title(title); ax.grid(False)
        fig.colorbar(im, ax=ax)
    fig.tight_layout(); save(fig, "p1_grid.png")
    return {f"C{c}_E{e}": dict(train=v[0], val=v[1], val_std=v[2], rounds_to_75=v[3]) for (c, e), v in stats.items()}


def fig_tests():
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    t1 = jl(R / "tests/t1_fedsgd_equivalence.json")
    ax = axes[0]
    ax.semilogy(range(1, 11), t1["n"]["per_round_max_abs_diff"], "o-", label="FedAvg (n-weighted) vs centralised GD")
    ax.axhline(t1["uniform"]["max_abs_diff"], color="r", ls="--", label=f"uniform-average mutant, 30 rounds")
    ax.axhline(t1["n"]["max_abs_diff"], color="C0", ls=":", label="FedAvg after 30 rounds")
    ax.axhline(np.finfo(np.float32).eps, color="gray", ls="-.", label="float32 machine epsilon")
    ax.set_xlabel("round"); ax.set_ylabel("max |w_FedAvg − w_central|"); ax.legend(fontsize=7)
    ax.set_title("T1: FedSGD equivalence (C=1, E=1, full batch)")
    t2 = jl(R / "tests/t2_client_drift.json")
    ax = axes[1]
    for k, lab in [("non_iid", "non-IID (writers)"), ("iid", "IID redeal (same data)")]:
        ax.loglog([r["E"] for r in t2[k]][1:], [r["rel_dev"] for r in t2[k]][1:], "o-", label=lab)
    ax.set_xlabel("local GD steps per round E"); ax.set_ylabel("‖w_FedAvg − w_central‖ / ‖w_central − w_0‖")
    ax.set_title("T2: deviation from centralised GD grows with E"); ax.legend(fontsize=8)
    t6 = jl(R / "tests/t6_random_labels.json")
    ax = axes[2]
    ax.plot(t6["eval_round"], t6["val_acc"], label="val accuracy, labels shuffled within clients")
    ax.axhline(t6["majority_val_rate"], color="k", ls="--", label="majority class rate")
    ax.axhline(1 / 62, color="gray", ls=":", label="uniform guess 1/62")
    ax.set_xlabel("round"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 0.15); ax.legend(fontsize=8)
    ax.set_title(f"T6: random labels (train acc on shuffled labels {t6['final_train_acc_on_shuffled']:.3f})")
    ax = axes[3]
    for i, E in enumerate([1, 5, 20]):
        band(ax, runs(f"grid/C0.1_E{E}/s*"), "val_acc", f"non-IID E={E}", color=f"C{i}")
        band(ax, runs(f"iid/E{E}/s*"), "val_acc", f"IID E={E}", color=f"C{i}", ls="--")
    ax.set_ylim(0.6, 0.86); ax.set_xlabel("round"); ax.set_ylabel("val accuracy"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("T9: same data dealt IID vs by writer (non-IID)")
    fig.tight_layout(); save(fig, "p1_tests.png")


# ---------------------------------------------------------------- Part 1.2
def fig_ray():
    rr = jl(R / "ray/m4_s0/run.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    seq = runs("grid/C0.05_E5/s0")
    for ax, k in zip(axes, ["loss", "acc"]):
        h = rr["history"]
        ax.plot(h["eval_round"], h[f"train_{k}"], label="train (Ray, 4 actors/round)")
        ax.plot(h["eval_round"], h[f"val_{k}"], label="validation (Ray)")
        ax.set_xlabel("communication round"); ax.set_ylabel(k)
    axes[0].set_title("Part 1.2: FedAvg with Ray actors, m=4, E=5: loss")
    axes[1].set_title("accuracy"); axes[1].set_ylim(0, 1)
    for ax in axes: ax.legend(fontsize=8)
    save(fig, "p1_ray_curves.png")
    # Gantt chart of actor lifecycles
    tl = jl(R / "ray/m4_s0/ray_timeline.json")["timeline"]
    rounds = [1, 2, 3, 4, 5, 6]
    sel = [t for t in tl if t[0] in rounds]
    T0 = min(t[2] for t in sel)
    fig, ax = plt.subplots(figsize=(14, 3.8))
    for rnd in rounds:
        ts = sorted([t for t in sel if t[0] == rnd], key=lambda t: t[3])
        for slot, (r_, cid, t_round, t_cr, t_s, t_e, t_k, pid) in enumerate(ts):
            y = slot
            ax.barh(y, t_s - t_round, left=t_round - T0, color="lightgray", edgecolor="k", lw=0.3)
            ax.barh(y, t_e - t_s, left=t_s - T0, color=f"C{rnd % 10}", edgecolor="k", lw=0.3)
            ax.barh(y, max(t_k - t_e, 0.02), left=t_e - T0, color="k")
            ax.text(t_s - T0 + (t_e - t_s) / 2, y, f"c{cid}", ha="center", va="center", fontsize=7, color="w")
        rs_ = min(t[2] for t in ts) - T0
        ax.axvline(rs_, color="gray", ls=":", lw=0.8); ax.text(rs_, 3.6, f"round {rnd}", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"actor slot {i}" for i in range(4)])
    ax.set_xlabel("wall-clock time [s] (Quest node, 1 CPU per actor)")
    ax.set_title("Actor lifecycles: gray = process start + data load, colour = local training (client id), "
                 "black = result returned / actor killed; server aggregation + evaluation between rounds")
    ax.set_ylim(-0.6, 4); ax.grid(axis="y", visible=False)
    save(fig, "p1_ray_gantt.png")
    p = R / "tests/r3_ray_scaling.json"
    if p.exists():
        rows = jl(p)["rows"]
        fig, ax = plt.subplots(figsize=(8, 4))
        Es = sorted({r["E"] for r in rows}); w = 0.2
        for i, (mode, cpus) in enumerate([("sequential", 1), ("ray", 1), ("ray", 2), ("ray", 4)]):
            vals = [next(r["sec_per_round"] for r in rows if r["E"] == E and r["mode"] == mode and r["cpus"] == cpus)
                    for E in Es]
            ax.bar(np.arange(len(Es)) + (i - 1.5) * w, vals, w, label=f"{mode}, {cpus} CPU")
        ax.set_xticks(range(len(Es))); ax.set_xticklabels([f"E={E}" for E in Es]); ax.set_yscale("log")
        ax.set_ylabel("seconds per round (4 clients)"); ax.legend(fontsize=8)
        ax.set_title("R3: wall clock per round")
        save(fig, "p1_ray_scaling.png")


# ---------------------------------------------------------------- Part 2
def fig_part2(main_b=0.1):
    S = jl(R / "dp/summary.json")
    row = next(r for r in S if r["b"] == main_b)
    rs = runs(f"dp/b{main_b:g}_lr{row['lr']:g}/s*")
    fig, ax = plt.subplots(figsize=(7, 4))
    band(ax, rs, "train_noisy_acc", "train accuracy on perturbed data (what clients train on)")
    band(ax, rs, "train_acc", "train accuracy on clean data")
    band(ax, rs, "val_noisy_acc", "val accuracy, perturbed")
    band(ax, rs, "val_acc", "val accuracy, clean")
    ax.axhline(row["test_acc"], color="k", ls="--", lw=1, label=f"test accuracy (clean) {row['test_acc']:.3f}")
    ax.set_xlabel("communication round"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1); ax.legend(fontsize=7)
    ax.set_title(f"Part 2.1: FedAvg on Laplace-perturbed data, b = {main_b}, C = 0.1, E = 5, lr = {row['lr']:g}")
    save(fig, "p2_curves.png")

    b = np.array([r["b"] for r in S])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axes[0]
    for k, lab, st in [("train_acc_noisy", "final train acc (perturbed training data)", "o-"),
                       ("train_acc_clean", "final train acc (same images, clean)", "s-"),
                       ("test_acc", "test acc (clean held-out)", "^-")]:
        m = np.array([r[k] for r in S]); s = np.array([r[k + "_std"] for r in S])
        ax.errorbar(b, m, yerr=s, fmt=st, capsize=3, label=lab)
    ax.errorbar(b, [r["oracle_test_acc"] for r in S], yerr=[r["oracle_test_acc_std"] for r in S], fmt="v--",
                color="C2", alpha=0.6, capsize=3, label="test acc if lr were chosen on clean val (oracle)")
    ax.axhline(0.0607, color="gray", ls=":", label="majority class")
    ax.set_xscale("symlog", linthresh=0.05); ax.set_xlabel("Laplace noise scale b"); ax.set_ylabel("accuracy")
    ax.set_title("Part 2.2: accuracy vs noise scale (lr chosen per b on perturbed val; 3 seeds)")
    ax.legend(fontsize=8); ax.set_ylim(0, 1)
    ax.set_xlim(0, max(b) * 1.15)
    ax = axes[1]
    ax.errorbar(b, [r["auc_clean_query"] for r in S], yerr=[r["auc_clean_query_std"] for r in S], fmt="o-",
                capsize=3, label="MIA AUC, attacker holds the clean image")
    ax.errorbar(b, [r["auc_noisy_query"] for r in S], yerr=[r["auc_noisy_query_std"] for r in S], fmt="s-",
                capsize=3, label="MIA AUC, attacker holds the perturbed record")
    ax.plot(b, [r["test_acc"] for r in S], "^--", color="C2", label="test accuracy")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xscale("symlog", linthresh=0.05); ax.set_xlabel("Laplace noise scale b")
    ax.set_xlim(0, max(b) * 1.15)
    ax.set_title("privacy vs utility: loss-threshold membership inference (ε per pixel = 1/b)")
    ax.legend(fontsize=8); ax.set_ylim(0, 1)
    fig.tight_layout(); save(fig, "p2_vs_b.png")

    # image grid
    datas, _ = load_federated(seed=0)
    from fl import dp
    bs = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 3]
    idx = [0, 5, 17, 40, 77]
    fig, axes = plt.subplots(len(idx), len(bs), figsize=(len(bs) * 1.3, len(idx) * 1.4))
    for j, bb in enumerate(bs):
        xp = dp.perturb(datas[0].x_train[idx], bb, dp.client_noise_rng(0, 0))
        for i in range(len(idx)):
            axes[i, j].imshow(xp[i].reshape(28, 28), cmap="gray_r", vmin=-0.5, vmax=1.5)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0: axes[i, j].set_title(f"b={bb}", fontsize=9)
            if j == 0: axes[i, j].set_ylabel(f"'{CLASS_NAMES[datas[0].y_train[idx[i]]]}'", fontsize=9)
    fig.suptitle("Client 0 training images after Laplace perturbation (display range clipped to [−0.5, 1.5])",
                 fontsize=9)
    save(fig, "p2_images.png")

    # per-class test accuracy vs b (non-standard)
    M = np.array([np.mean([s["per_class_test"] for s in r["seeds"]], axis=0) for r in S]).T
    raw, _ = load_raw(); cnt = np.bincount(np.concatenate([y for _, y in raw]), minlength=N_CLASSES)
    order = np.argsort(-M[:, 0])
    fig, ax = plt.subplots(figsize=(10, 11))
    im = ax.imshow(M[order], aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(S))); ax.set_xticklabels([f"{r['b']:g}" for r in S]); ax.set_xlabel("noise scale b")
    ax.set_yticks(range(N_CLASSES))
    ax.set_yticklabels([f"{CLASS_NAMES[c]} ({cnt[c]})" for c in order], fontsize=6)
    ax.set_title("test accuracy per class (rows sorted by clean accuracy; training count in brackets)")
    fig.colorbar(im, ax=ax, fraction=0.03); ax.grid(False)
    save(fig, "p2_per_class.png")

    d2 = jl(R / "tests/d2_zero_noise.json")
    fig, ax = plt.subplots(figsize=(6, 4))
    bb = np.array(d2["b"])
    ax.loglog(bb, np.maximum(d2["relu_flips"], 0.5), "o-", label="# ReLU on/off flips (10 clients)")
    ax.loglog(bb, d2["weight_deviation"], "s-", label="‖w(b) − w(0)‖ after one round")
    ax.loglog(bb, 1e6 * bb, "k:", lw=0.8, label="slope 1")
    ax.loglog(bb, 0.3 * np.sqrt(bb), "k--", lw=0.8, label="slope 1/2")
    ax.set_xlabel("noise scale b"); ax.legend(fontsize=8)
    ax.set_title(f"D2: flips ∝ b^{d2['slope_flips_vs_b']:.2f}, deviation ∝ b^{d2['slope_deviation_vs_b']:.2f}")
    save(fig, "p2_relu_flips.png")


if __name__ == "__main__":
    out = {}
    for f in [fig_data, fig_main_curves, fig_grid, fig_tests, fig_ray, fig_part2]:
        try:
            r = f()
            if r: out[f.__name__] = r
        except FileNotFoundError as e:
            print(f"skip {f.__name__}: {e}")
    (R / "plot_stats.json").write_text(json.dumps(out, indent=1, default=float))
