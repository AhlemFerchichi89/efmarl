"""Evaluate trained policies (and RCO / MPC) on held-out test episodes.

  python scripts/evaluate.py --methods ours maddpg ... rco mpc --basins rur periyar cumberland \
         --seeds 0 1 2 3 4 --tag main

Writes results/<tag>/episodes.csv  (one row per method x seed x scenario x test episode):
the single source for Tables 2, 3, 8 and the statistical tests.
"""
import argparse
import csv
import os

import numpy as np

from common import FIXED, build, load_cfg, make_interpreter

from efmarl.baselines.rule_based import MPC, RuleCurve
from efmarl.env.events import make_event
from efmarl.eval.runner import ControllerPolicy, run_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--basins", nargs="+", default=["rur", "periyar", "cumberland"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=None, help="test episodes per scenario (default 100)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--train_tag", default=None, help="checkpoint tag (default = tag)")
    ap.add_argument("--train_basins", default=None, help="e.g. rur+periyar for leave-one-basin-out")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--llm", default="qwen", choices=["qwen", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    cfg = load_cfg(overrides=args.set)
    n = args.n or cfg["test_episodes_per_scenario"]
    interp = make_interpreter(cfg, args.llm)
    os.makedirs(f"results/{args.tag}", exist_ok=True)
    path = f"results/{args.tag}/episodes.csv"
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["method", "seed", "basin", "scenario", "episode", "success", "overtop", "downstream_exceed",
                    "E_peak", "T_unsafe", "R_peak", "C_ctrl", "request_rate", "du_after_request"])
    for method in args.methods:
        for b in args.basins:
            env, obs, scen, basin = build(b, method, cfg, interp)
            seeds = [0] if method in FIXED else args.seeds
            for seed in seeds:
                if method == "rco":
                    pol = ControllerPolicy(RuleCurve(env))
                elif method == "mpc":
                    pol = ControllerPolicy(MPC(env, cfg["horizon_h"], 6, tuple(cfg["decision"]["lambdas"])))
                else:
                    import torch
                    from common import agent_cfg
                    from efmarl.agents.maddpg import MADDPG
                    pol = MADDPG([obs.obs_dim(0), obs.obs_dim(1)], agent_cfg(cfg, method),
                                 device="cuda" if torch.cuda.is_available() else "cpu")
                    tb = args.train_basins or b
                    pol.load(os.path.join("runs", args.train_tag or args.tag, method, tb, f"seed{seed}", args.ckpt))
                for s in scen:
                    for k in range(n):
                        es = cfg["test_seeds_offset"] + 1000 * ord(s.id[0]) + k     # identical across methods
                        ev = make_event(basin, s, np.random.default_rng(es), train=False, test_jitter=True)
                        m, _ = run_episode(env, obs, pol, ev, seed=es, method=method)
                        w.writerow([method, seed, b, s.id, k, int(m["success"]), int(m["overtop"]),
                                    int(m["downstream_exceed"]), m["E_peak"], m["T_unsafe"], m["R_peak"],
                                    m["C_ctrl"], m["request_rate"], m["du_after_request"]])
                    f.flush()
                    print(method, seed, b, s.id, "done")


if __name__ == "__main__":
    main()
