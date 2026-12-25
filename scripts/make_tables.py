"""One-at-a-time hyper-parameter sensitivity (Reviewer 4 C1, new Section 5.7).

For each parameter, every non-default value is trained (3 seeds by default)
and evaluated; fused-belief quality (Brier / ECE) is computed on the common
rule-curve trajectories.  Results: results/sens_<name>_<value>/...
Table 9 and Figure 8: python scripts/make_sensitivity_table.py

  python scripts/sensitivity.py --seeds 0 1 2 [--only evidence.n0 decision.rho]
"""
import argparse
import subprocess

GRID = {
    "evidence.n0": [1, 5, 10],
    "evidence.r_gauge": [0.70, 0.80, 0.95],
    "llm.n_samples": [1, 3, 10],
    "llm.temperature": [0.3, 1.0],
    "evidence.text_age_tau_h": [6, 24],
    "evidence.message_tc_h": [6, 24],
    "reliability.alpha_min": [0.01, 0.10],
    "reliability.lr": [0.01, 0.10],
    "decision.rho": [0.5, 0.9],
    "decision.beta_th": [0.3, 0.5],
    "decision.beta_hard": [0.6, 0.8],
    "decision.c_info": [0.025, 0.10],
    "decision.lambda_g": [0.25, 1.0],
    "llm.zeta_uniform": [True],                 # calibration table replaced by zeta = 1
    "llm.zeta_scale": [0.8, 1.2],               # calibration table perturbed by -20 % / +20 %
    "evidence.self_consistency": [False],       # delta_sc = 0
}
PAIRED = {"reliability.alpha_min": "reliability.alpha_max"}     # [0.01,0.99] and [0.10,0.90]


def run(cmd):
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--basins", nargs="+", default=["rur", "periyar", "cumberland"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--n_fusion", default="100", help="test events per scenario for Brier/ECE")
    ap.add_argument("--skip_train", action="store_true", help="only (re)compute evaluation and fusion quality")
    args = ap.parse_args()
    for key, values in GRID.items():
        if args.only and key not in args.only:
            continue
        for v in values:
            sets = [f"{key}={v}"]
            if key in PAIRED:
                sets.append(f"{PAIRED[key]}={round(1 - v, 2)}")
            tag = f"sens_{key.split('.')[-1]}_{v}"
            if not args.skip_train:
                for b in args.basins:
                    for s in args.seeds:
                        run(["python", "scripts/train.py", "--method", "ours", "--basin", b, "--seed", s,
                             "--tag", tag, "--set", *sets])
            run(["python", "scripts/evaluate.py", "--methods", "ours", "--seeds", *args.seeds,
                 "--tag", tag, "--set", *sets])
            # Brier / ECE of the fused belief on the common rule-curve trajectories
            run(["python", "scripts/fusion_quality.py", "--tag", tag, "--variants", "full",
                 "--n", args.n_fusion, "--set", *sets])
    print("Then build Table 9 and Figure 8:  python scripts/make_sensitivity_table.py")


if __name__ == "__main__":
    main()
