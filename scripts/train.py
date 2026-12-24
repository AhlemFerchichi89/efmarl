"""Train one learned method on one configuration (or several, for leave-one-basin-out).

Example:
  python scripts/train.py --method ours --basin rur --seed 0
  python scripts/train.py --method ours --basin rur --seed 0 --set evidence.within_rule=yager --tag yager
  python scripts/train.py --method ours --basin rur periyar --seed 0 --tag lobo_test_cumberland

Writes runs/<tag>/<method>/<basins>/seed<k>/{config.yaml, results.csv, validation.csv, best.pt, final.pt}
"""
import argparse
import csv
import os
import time

import numpy as np
import yaml

from common import BASINS, agent_cfg, build, load_cfg, make_interpreter

from efmarl.env.events import make_event, training_scenario
from efmarl.eval.runner import run_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--basin", nargs="+", required=True, choices=list(BASINS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--llm", default="qwen", choices=["qwen", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--val_every", type=int, default=50)
    args = ap.parse_args()

    import torch
    from efmarl.agents.maddpg import MADDPG
    cfg = load_cfg(overrides=args.set)
    if args.episodes:
        cfg["episodes"] = args.episodes
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    import random; random.seed(args.seed)
    interp = make_interpreter(cfg, args.llm)
    builds = {b: build(b, args.method, cfg, interp) for b in args.basin}
    env0, obs0, _, _ = builds[args.basin[0]]
    dims = [obs0.obs_dim(0), obs0.obs_dim(1)]
    dev = args.device if torch.cuda.is_available() else "cpu"
    agent = MADDPG(dims, agent_cfg(cfg, args.method), device=dev,
                   guidance=args.method in ("ours", "llm_ne"))
    out = os.path.join("runs", args.tag, args.method, "+".join(args.basin), f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump({**cfg, "_args": vars(args)}, f)
    fr = open(os.path.join(out, "results.csv"), "w", newline="")
    w = csv.writer(fr)
    w.writerow(["episode", "basin", "scenario_type", "success", "return1", "return2", "critic1", "critic2",
                "actor1", "actor2", "noise", "gumbel_temp", "lr_actor", "lr_critic", "request_rate",
                "E_peak", "T_unsafe", "R_peak", "C_ctrl", "seconds"])
    fv = open(os.path.join(out, "validation.csv"), "w", newline="")
    wv = csv.writer(fv); wv.writerow(["episode", "scenario", "success_rate"])
    best = -1.0
    rng = np.random.default_rng(args.seed)
    for ep in range(cfg["episodes"]):
        t0 = time.time()
        bkey = args.basin[ep % len(args.basin)]
        env, obs, scen, basin = builds[bkey]
        sc = training_scenario(rng)
        event = make_event(basin, sc, rng, train=True)
        agent.reset()
        rets = [0.0, 0.0]

        def on_tr(o, a, r, o2, d, inf):
            rets[0] += r[0]; rets[1] += r[1]
            agent.on_transition(o, a, r, o2, d, inf)
        met, _ = run_episode(env, obs, agent, event, seed=args.seed * 1_000_000 + ep, explore=True,
                             on_transition=on_tr, method=args.method)
        agent.end_episode()
        L = agent.last_losses
        w.writerow([ep, bkey, sc.type, int(met["success"]), rets[0], rets[1], L.get("critic1"), L.get("critic2"),
                    L.get("actor1"), L.get("actor2"), agent.noise(), agent.gtemp(), agent.cfg.lr_actor,
                    agent.cfg.lr_critic, met["request_rate"], met["E_peak"], met["T_unsafe"], met["R_peak"],
                    met["C_ctrl"], time.time() - t0])
        fr.flush()
        if (ep + 1) % args.val_every == 0 or ep == cfg["episodes"] - 1:
            rates = []
            for b in args.basin:
                env, obs, scen, basin = builds[b]
                for s in scen:
                    succ = []
                    for k in range(5):                                   # validation seeds (disjoint)
                        vr = np.random.default_rng(cfg["val_seeds_offset"] + 97 * k)
                        ev = make_event(basin, s, vr, train=False, test_jitter=True)
                        agent.reset()
                        m, _ = run_episode(env, obs, agent, ev, seed=cfg["val_seeds_offset"] + k, method=args.method)
                        succ.append(m["success"])
                    rates.append(np.mean(succ))
                    wv.writerow([ep, f"{b}:{s.id}", np.mean(succ)])
            fv.flush()
            if np.mean(rates) >= best:
                best = float(np.mean(rates))
                agent.save(os.path.join(out, "best.pt"))
    agent.save(os.path.join(out, "final.pt"))
    if hasattr(interp, "stats"):
        with open(os.path.join(out, "llm_stats.yaml"), "w") as f:
            yaml.safe_dump(vars(interp.stats), f)
    print("done", out, "best validation success", best)


if __name__ == "__main__":
    main()
