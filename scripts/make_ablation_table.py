"""Table 8 (Reviewer 5, Comment 4): flood-control performance of each ablation variant.

Reads results/<main_tag>/episodes.csv (full model = method 'ours') and results/abl_<variant>/episodes.csv,
compares every variant with the full model on matched test episodes (same seed, basin, scenario, episode):
McNemar on success, Wilcoxon on T_unsafe and E_peak, Holm-adjusted across variants.

   python scripts/make_ablation_table.py                       # all variants found
   python scripts/make_ablation_table.py --variants no_text dempster yager no_inter pcr5_between \
          fixed_rel no_info no_cred rho0
Outputs: results/ablation_control/table8_ablation_control.{csv,md} and table8_per_scenario.{csv,md}
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from efmarl.eval.metrics import holm, mcnemar, wilcoxon  # noqa: E402

LABELS = {
    "full": "Full model",
    "no_text": "Without textual evidence",
    "dempster": "Dempster instead of PCR5 (within)",
    "yager": "Yager instead of PCR5 (within)",
    "no_inter": "Without inter-agent fusion",
    "pcr5_between": "PCR5 instead of cautious rule (between)",
    "fixed_rel": "Fixed reliability (no online update)",
    "realised_ref": "Realised-outcome reliability reference",
    "no_info": "Without information seeking",
    "hold_only": "Hold-only information action",
    "no_cred": "Without credibility weighting (c = 1)",
    "rho0": "Belief only (rho = 0)",
}
DEFAULT = ["no_text", "dempster", "yager", "no_inter", "pcr5_between", "fixed_rel", "no_info", "no_cred", "rho0"]
KEY = ["seed", "basin", "scenario", "episode"]


def summary(df):
    return {"eta": 100 * df.success.mean(), "R_peak": df.R_peak.mean(), "E_peak": df.E_peak.mean(),
            "T_unsafe": df.T_unsafe.mean(), "C_ctrl": df.C_ctrl.mean(), "n": len(df)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main_tag", default="main")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--out", default="results/ablation_control")
    a = ap.parse_args()

    full = pd.read_csv(f"results/{a.main_tag}/episodes.csv")
    full = full[full.method == "ours"]
    variants = a.variants or [v for v in LABELS if v != "full" and os.path.exists(f"results/abl_{v}/episodes.csv")]
    if not a.variants:
        variants = [v for v in DEFAULT if v in variants] + [v for v in variants if v not in DEFAULT]

    rows = [{"Variant": LABELS["full"], **summary(full)}]
    per_scen = [{"Variant": LABELS["full"], **(full.groupby("scenario").success.mean() * 100).to_dict()}]
    p_s, p_t, p_e = {}, {}, {}
    ref = full.set_index(KEY)
    for v in variants:
        d = pd.read_csv(f"results/abl_{v}/episodes.csv")
        d = d[d.method == "ours"]
        j = ref.join(d.set_index(KEY), lsuffix="_f", rsuffix="_v", how="inner")
        p_s[v] = mcnemar(j.success_f.to_numpy(bool), j.success_v.to_numpy(bool))
        p_t[v] = wilcoxon(j.T_unsafe_f.to_numpy(), j.T_unsafe_v.to_numpy())
        p_e[v] = wilcoxon(j.E_peak_f.to_numpy(), j.E_peak_v.to_numpy())
        r = {"Variant": LABELS.get(v, v), **summary(d), "n_matched": len(j),
             "d_eta_pp": 100 * (j.success_v.mean() - j.success_f.mean()), "_v": v}
        rows.append(r)
        per_scen.append({"Variant": LABELS.get(v, v), **(d.groupby("scenario").success.mean() * 100).to_dict()})
    hs, ht, he = holm(p_s), holm(p_t), holm(p_e)
    for r in rows[1:]:
        v = r.pop("_v")
        r["p_McNemar_Holm"], r["p_Wilcoxon_Tunsafe_Holm"], r["p_Wilcoxon_Epeak_Holm"] = hs[v], ht[v], he[v]

    os.makedirs(a.out, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(f"{a.out}/table8_ablation_control.csv", index=False)
    show = t.copy()
    for c, f in (("eta", "{:.1f}"), ("R_peak", "{:.1f}"), ("E_peak", "{:.3f}"), ("T_unsafe", "{:.1f}"),
                 ("C_ctrl", "{:.2f}"), ("d_eta_pp", "{:+.1f}")):
        show[c] = show[c].map(lambda x, f=f: "" if pd.isna(x) else f.format(x))
    open(f"{a.out}/table8_ablation_control.md", "w").write(show.to_markdown(index=False, floatfmt=".3g"))
    ps = pd.DataFrame(per_scen).round(1)
    ps.to_csv(f"{a.out}/table8_per_scenario.csv", index=False)
    open(f"{a.out}/table8_per_scenario.md", "w").write(ps.to_markdown(index=False))
    print(show.to_markdown(index=False, floatfmt=".3g")); print(); print(ps.to_markdown(index=False))


if __name__ == "__main__":
    main()
