"""Build the result tables and statistical tests from results/<tag>/episodes.csv.

Outputs (markdown + CSV) in results/<tag>/tables/:
  table2_success.*      success rate per scenario, mean +- SD across seeds
  table3_hydro.*        R_peak, E_peak, T_unsafe, C_ctrl on the SAME pooled episodes
                        (overall mean +- episode SD, mean | failure, median [IQR])
  table_violations.*    overtopping / downstream-exceedance episode rates (Reviewer 1 C7)
  table_stats.*         McNemar (success) and Wilcoxon (continuous) vs. 'ours', Holm-adjusted
  seed_level.csv        per-seed means (supplementary material)
"""
import argparse
import os

import numpy as np
import pandas as pd

from common import BASINS  # noqa: F401  (sets sys.path)

from efmarl.eval.metrics import holm, mcnemar, wilcoxon, zero_inflated_summary

ORDER = ["rco", "mpc", "maddpg", "llm_ne", "marlin", "marlin_orig", "bf", "ddef", "fzf", "ours"]
NAMES = {"rco": "RCO", "mpc": "MPC", "maddpg": "MADDPG", "llm_ne": "LLM-NE", "marlin": "MARLIN-Obs",
         "marlin_orig": "MARLIN-Orig", "bf": "BF", "ddef": "DDEF", "fzf": "FZF", "ours": "Ours"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--ref", default="ours")
    args = ap.parse_args()
    df = pd.read_csv(f"results/{args.tag}/episodes.csv")
    out = f"results/{args.tag}/tables"
    os.makedirs(out, exist_ok=True)
    methods = [m for m in ORDER if m in df.method.unique()]
    scen = sorted(df.scenario.unique())

    # ---- Table 2: success rate (%) per scenario, mean +- SD over seeds
    per_seed = df.groupby(["method", "seed", "scenario"]).success.mean().mul(100).reset_index()
    per_seed.to_csv(f"{out}/seed_level.csv", index=False)
    rows = []
    for m in methods:
        r = {"Method": NAMES[m]}
        sub = per_seed[per_seed.method == m]
        for s in scen:
            v = sub[sub.scenario == s].success
            r[s] = f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}"
        mean_by_seed = sub.groupby("seed").success.mean()
        r["Mean"] = (f"{mean_by_seed.mean():.1f} ± {mean_by_seed.std(ddof=1):.1f}"
                     if len(mean_by_seed) > 1 else f"{mean_by_seed.mean():.1f}")
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(f"{out}/table2_success.csv", index=False)
    open(f"{out}/table2_success.md", "w").write(t2.to_markdown(index=False))

    # ---- Table 3: hydrological metrics on the same pooled episodes
    rows = []
    for m in methods:
        sub = df[df.method == m]
        r = {"Method": NAMES[m], "R_peak": f"{sub.R_peak.mean():.1f} ± {sub.R_peak.std(ddof=1):.1f}",
             "C_ctrl": f"{sub.C_ctrl.mean():.2f} ± {sub.C_ctrl.std(ddof=1):.2f}"}
        for col in ("E_peak", "T_unsafe"):
            z = zero_inflated_summary(sub[col].to_numpy(), sub.success.to_numpy(bool))
            fmt = ".3f" if col == "E_peak" else ".1f"
            r[col] = (f"{z['mean']:{fmt}} ± {z['sd']:{fmt}} | fail: {z['mean_given_failure']:{fmt}} | "
                      f"med {z['median']:{fmt}} [{z['iqr'][0]:{fmt}}–{z['iqr'][1]:{fmt}}]")
        r["n_episodes"] = len(sub)
        r["success_%"] = f"{100 * sub.success.mean():.1f}"
        rows.append(r)
    t3 = pd.DataFrame(rows)
    t3.to_csv(f"{out}/table3_hydro.csv", index=False)
    open(f"{out}/table3_hydro.md", "w").write(t3.to_markdown(index=False))

    # ---- violation rates (hard constraints are never violated by construction)
    v = df.groupby("method")[["overtop", "downstream_exceed"]].mean().mul(100).round(1)
    v.index = [NAMES[i] for i in v.index]
    v.to_csv(f"{out}/table_violations.csv")
    open(f"{out}/table_violations.md", "w").write(v.to_markdown())

    # ---- statistics vs reference method on matched episodes
    key = ["seed", "basin", "scenario", "episode"]
    ref = df[df.method == args.ref].set_index(key)
    p_succ, p_cont, rows = {}, {}, []
    for m in methods:
        if m == args.ref:
            continue
        other = df[df.method == m].copy()
        if m in ("rco", "mpc"):           # deterministic: compare against every seed of ref
            other = pd.concat([other.assign(seed=s) for s in ref.index.get_level_values(0).unique()])
        other = other.set_index(key)
        j = ref.join(other, lsuffix="_ref", rsuffix="_oth", how="inner")
        if j.empty:
            continue
        p_succ[m] = mcnemar(j.success_ref.to_numpy(bool), j.success_oth.to_numpy(bool))
        p_cont[m] = wilcoxon(j.T_unsafe_ref.to_numpy(), j.T_unsafe_oth.to_numpy())
        rows.append({"vs": NAMES[m], "n_matched": len(j), "Δsuccess_pp": 100 * (j.success_ref.mean() - j.success_oth.mean()),
                     "p_McNemar": p_succ[m], "p_Wilcoxon_Tunsafe": p_cont[m]})
    hs, hc = holm(p_succ), holm(p_cont)
    for r in rows:
        k = [m for m in NAMES if NAMES[m] == r["vs"]][0]
        r["p_McNemar_Holm"], r["p_Wilcoxon_Holm"] = hs[k], hc[k]
    ts = pd.DataFrame(rows)
    ts.to_csv(f"{out}/table_stats.csv", index=False)
    open(f"{out}/table_stats.md", "w").write(ts.to_markdown(index=False, floatfmt=".4g"))
    print(t2.to_markdown(index=False)); print(); print(t3.to_markdown(index=False)); print(); print(ts.to_markdown(index=False))


if __name__ == "__main__":
    main()
