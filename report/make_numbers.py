"""Writes report/numbers.tex (macros) and the generated tables from the result JSON files, so that the text cannot
drift from the data.   python report/make_numbers.py
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "report"


def jl(p):
    return json.loads((R / p).read_text())


def f3(x):
    return f"{x:.3f}"


def pm(v):
    return f"{np.mean(v):.3f} $\\pm$ {np.std(v):.3f}"


def main():
    m = {}
    tests = [jl(f"grid/C0.1_E5/s{s}/test.json") for s in range(3)]
    m["PoneTest"] = pm([t["test_acc"] for t in tests])
    m["PoneTestS"] = ", ".join(f3(t["test_acc"]) for t in tests)
    m["PoneVal"] = pm([t["final_val_acc"] for t in tests])
    m["PoneTrain"] = pm([t["final_train_acc"] for t in tests])
    nd = jl("tests/t7b_test_without_duplicates.json")
    m["PoneTestNoDup"] = pm([nd[f"results/grid/C0.1_E5/s{s}"]["no_dup"] for s in range(3)])
    cen = jl("centralized/centralized.json")["runs"]
    m["CenTest"] = pm([r["test_acc"] for r in cen])
    ray = jl("ray/m4_s0/test.json")
    m["RayTest"] = f3(ray["test_acc"]); m["RayVal"] = f3(ray["final_val_acc"]); m["RayTrain"] = f3(ray["final_train_acc"])
    t1 = jl("tests/t1_fedsgd_equivalence.json")
    m["TOneN"] = f"${t1['n']['max_abs_diff']:.1e}".replace("e-0", "\\cdot10^{-") + "}$"
    m["TOneU"] = f"${t1['uniform']['max_abs_diff']:.1e}".replace("e-0", "\\cdot10^{-") + "}$"
    iid = []
    for E in [1, 5, 20]:
        a = np.mean([json.loads(Path(f).read_text())["history"]["val_acc"][-1] for f in glob.glob(str(R / f"iid/E{E}/s*/run.json"))])
        b = np.mean([json.loads(Path(f).read_text())["history"]["val_acc"][-1] for f in glob.glob(str(R / f"grid/C0.1_E{E}/s*/run.json"))])
        iid.append(f"$E={E}$: {a:.3f} vs {b:.3f}")
    m["TNineIID"] = "IID vs non-IID val acc " + "; ".join(iid)
    S = {r["b"]: r for r in jl("dp/summary.json")}
    m["DpTestA"] = f3(S[0.1]["test_acc"]); m["DpTestB"] = f3(S[0.5]["test_acc"])
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))

    # first 10 rounds
    t8 = jl("tests/t8_first_rounds.json")["rows"]
    lines = ["\\begin{tabular}{rlrrrrr}", "\\toprule",
             "round & selected clients & $\\bar L_\\text{before}$ & $\\bar L_\\text{after}$ & $\\overline{\\|\\Delta w_k\\|}$ & $\\|\\Delta w\\|$ & $L_\\text{train}$ \\\\", "\\midrule"]
    for r in t8:
        cl = ",".join(map(str, r["clients"][:5])) + ",\\dots"
        lines.append(f"{r['round']} & {cl} & {np.mean(r['loss_before']):.3f} & {np.mean(r['loss_after']):.3f} & "
                     f"{np.mean(r['update_norm']):.2f} & {r['global_step']:.2f} & {r['global_train_loss']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_first10.tex").write_text("\n".join(lines))

    # R3
    rows = jl("tests/r3_ray_scaling.json")["rows"]
    Es = sorted({r["E"] for r in rows})
    lines = ["\\begin{tabular}{rrrrrrrc}", "\\toprule",
             "$E$ & sequential & Ray 1 CPU & Ray 2 CPU & Ray 4 CPU & spawn [s] & train [s] & identical \\\\", "\\midrule"]
    for E in Es:
        rr = {(r["mode"], r["cpus"]): r for r in rows if r["E"] == E}
        r4 = rr[("ray", 4)]
        ident = all(rr[("ray", c)]["identical_to_sequential"] for c in (1, 2, 4))
        lines.append(f"{E} & {rr[('sequential', 1)]['sec_per_round']:.2f} & {rr[('ray', 1)]['sec_per_round']:.2f} & "
                     f"{rr[('ray', 2)]['sec_per_round']:.2f} & {r4['sec_per_round']:.2f} & {r4['spawn_s']:.2f} & "
                     f"{r4['train_s']:.2f} & {'yes' if ident else 'no'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_r3.tex").write_text("\n".join(lines))

    # Part 2 main table
    lines = ["\\begin{tabular}{rrrrrrrrrrr}", "\\toprule",
             "$b$ & $\\varepsilon_\\text{px}$ & lr & train (pert.) & train (clean) & val (pert.) & val (clean) & test & test (oracle lr) & MIA clean & MIA pert. \\\\",
             "\\midrule"]
    for b in sorted(S):
        r = S[b]
        eps = "$\\infty$" if b == 0 else f"{1 / b:.3g}"
        lines.append(f"{b:g} & {eps} & {r['lr']:g} & {r['train_acc_noisy']:.3f} & {r['train_acc_clean']:.3f} & "
                     f"{r['val_acc_noisy']:.3f} & {r['val_acc_clean']:.3f} & {r['test_acc']:.3f}$\\pm${r['test_acc_std']:.3f} & "
                     f"{r['oracle_test_acc']:.3f} ({r['oracle_lr']:g}) & {r['auc_clean_query']:.3f} & {r['auc_noisy_query']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_dp.tex").write_text("\n".join(lines))

    # ablations
    lines = ["\\begin{tabular}{rlrrrrrr}", "\\toprule",
             "$b$ & noise & lr & train (pert.) & train (clean) & val (pert.) & test & MIA pert. \\\\", "\\midrule"]
    for b in [0.1, 0.5, 1.0]:
        for name, lab in [("dp", "fixed (assignment)"), ("dp_fresh", "fresh every epoch"), ("dp_clip", "fixed, clipped to [0,1]")]:
            p = R / name / "summary.json"
            if not p.exists():
                continue
            rr = {r["b"]: r for r in json.loads(p.read_text())}
            if b not in rr:
                continue
            r = rr[b]
            lines.append(f"{b:g} & {lab} & {r['lr']:g} & {r['train_acc_noisy']:.3f} & {r['train_acc_clean']:.3f} & "
                         f"{r['val_acc_noisy']:.3f} & {r['test_acc']:.3f}$\\pm${r['test_acc_std']:.3f} & {r['auc_noisy_query']:.3f} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (OUT / "tab_ablation.tex").write_text("\n".join(lines))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
