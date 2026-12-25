"""Table 9 and Figure 8 (Reviewer 4, Comment 1): one-at-a-time sensitivity of the proposed method.

Reads the default run (results/<main_tag>/episodes.csv, method 'ours', and results/<main_tag>/fusion_quality.csv,
variant 'full') and every results/sens_<param>_<value>/ produced by scripts/sensitivity.py.
For each setting: success rate eta (mean over seeds and scenarios), change from the default (pp), Brier score
and ECE of the fused belief (mean over basins).

   python scripts/make_sensitivity_table.py [--main_tag main] [--seeds 0 1 2]
Outputs: results/sensitivity/table9_sensitivity.{csv,md}, table9_per_scenario.csv, fig8_sensitivity.{pdf,png}
"""
import argparse
import glob
import os

import pandas as pd

# parameter key (as in sensitivity.py) -> (group, label, default value, formatter)
PARAMS = {
    "n0": ("Forecast evidence", "$N_0$", 3, str),
    "r_gauge": ("Gauge evidence", "$r_G$", 0.90, str),
    "n_samples": ("LLM evidence", "$N_s$", 5, str),
    "temperature": ("LLM evidence", "Temperature", 0.7, str),
    "zeta_uniform": ("LLM evidence", r"Calibration table $\zeta(h)$", "fitted", lambda v: "uniform"),
    "zeta_scale": ("LLM evidence", r"Calibration table $\zeta(h)$", "fitted", lambda v: f"{float(v):.0%} of fitted"),
    "self_consistency": ("LLM evidence", r"Self-consistency $\delta_{sc}$", "with", lambda v: "without"),
    "text_age_tau_h": ("Discounting", "$T$ (h)", 12, str),
    "message_tc_h": ("Discounting", "$T_c$ (h)", 12, str),
    "alpha_min": ("Discounting", r"$[\alpha_{\min}, \alpha_{\max}]$", "[0.05, 0.95]",
                  lambda v: f"[{float(v):.2f}, {1 - float(v):.2f}]"),
    "lr": ("Discounting", r"$\eta_\alpha$", 0.05, str),
    "rho": ("Decision", r"$\rho$", 0.7, str),
    "beta_th": ("Decision", r"$\beta_{th}$", 0.40, str),
    "beta_hard": ("Decision", r"$\beta_{hard}$", 0.70, str),
    "c_info": ("Decision", r"$c_{info}$", 0.05, str),
    "lambda_g": ("Decision", r"$\lambda_g$", 0.5, str),
}


def eta_of(path, seeds):
    d = pd.read_csv(path)
    d = d[d.method == "ours"]
    if seeds:
        d = d[d.seed.isin(seeds)]
    per_scen = d.groupby("scenario").success.mean() * 100
    return 100 * d.success.mean(), per_scen, d


def fusion_of(path):
    if not os.path.exists(path):
        return float("nan"), float("nan")
    f = pd.read_csv(path)
    f = f[f.variant == "full"]
    return f.brier.mean(), f.ece_pct.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main_tag", default="main")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2],
                    help="seeds used for the default row (same seeds as the sensitivity runs)")
    ap.add_argument("--out", default="results/sensitivity")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    eta0, scen0, _ = eta_of(f"results/{a.main_tag}/episodes.csv", a.seeds)
    bs0, ece0 = fusion_of(f"results/{a.main_tag}/fusion_quality.csv")
    rows = [dict(group="Default", parameter="All parameters at default", value="default", eta=eta0, d_eta=0.0,
                 brier=bs0, ece=ece0, key="", raw="")]
    scen_rows = [{"setting": "default", **scen0.round(1).to_dict()}]
    for d in sorted(glob.glob("results/sens_*")):
        name = os.path.basename(d)[len("sens_"):]
        key, val = name.rsplit("_", 1)
        if key not in PARAMS or not os.path.exists(f"{d}/episodes.csv"):
            continue
        group, label, default, fmt = PARAMS[key]
        eta, scen, _ = eta_of(f"{d}/episodes.csv", None)
        bs, e = fusion_of(f"{d}/fusion_quality.csv")
        rows.append(dict(group=group, parameter=label, value=fmt(val), eta=eta, d_eta=eta - eta0,
                         brier=bs, ece=e, key=key, raw=val, default=default))
        scen_rows.append({"setting": f"{key}={val}", **scen.round(1).to_dict()})

    order = list(PARAMS)
    t = pd.DataFrame(rows)
    t["_o"] = t.key.map(lambda k: order.index(k) if k in order else -1)
    t = t.sort_values(["_o", "raw"]).drop(columns="_o")
    t.to_csv(f"{a.out}/table9_sensitivity.csv", index=False)
    show = t[["group", "parameter", "value", "eta", "d_eta", "brier", "ece"]].copy()
    show["eta"] = show.eta.map("{:.1f}".format)
    show["d_eta"] = show.d_eta.map("{:+.1f}".format)
    show["brier"] = show.brier.map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    show["ece"] = show.ece.map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
    open(f"{a.out}/table9_sensitivity.md", "w").write(show.to_markdown(index=False))
    pd.DataFrame(scen_rows).to_csv(f"{a.out}/table9_per_scenario.csv", index=False)
    print(show.to_markdown(index=False))
    print("\nLargest change in eta:", t.loc[t.d_eta.abs().idxmax(), ["parameter", "value", "d_eta"]].to_dict())

    # ---- Figure 8: change in success rate for every tested value, grouped by parameter
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    import matplotlib.pyplot as plt
    s = t[t.key != ""].reset_index(drop=True)
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 0.22 * len(s) + 1.0))
    y = range(len(s))[::-1]
    colors = ["#2a7f62" if v >= 0 else "#c0504d" for v in s.d_eta]
    ax.barh(list(y), s.d_eta, color=colors, height=0.6)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{p} = {v}" for p, v in zip(s.parameter, s.value)])
    ax.set_xlabel(r"Change in success rate $\Delta\eta$ (percentage points) relative to the default")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(f"{a.out}/fig8_sensitivity.pdf")
    fig.savefig(f"{a.out}/fig8_sensitivity.png", dpi=200)


if __name__ == "__main__":
    main()
