"""Computational cost per decision step (Section 5.5.2, Table 6, revised).

Reports SEPARATELY (Reviewer 3):
  (a) evidence construction + fusion (both agents), cached LLM outputs
  (b) policy inference (both agents)
  (c) live Qwen2.5-1.5B generation: per generation and per decision step
      (N_s = 5 samples x 2 agents), prompt / output tokens, peak memory, hardware
  python scripts/latency.py --steps 1000 --live 50
"""
import argparse
import os
import platform
import time

import numpy as np
import yaml

from common import agent_cfg, build, load_cfg, make_interpreter

from efmarl.env.events import Scenario, make_event


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--live", type=int, default=50, help="number of live (uncached) LLM decision steps")
    ap.add_argument("--basin", default="rur")
    args = ap.parse_args()
    import torch
    from efmarl.agents.maddpg import MADDPG
    cfg = load_cfg()
    interp = make_interpreter(cfg, "qwen")
    env, obs, scen, basin = build(args.basin, "ours", cfg, interp)
    agent = MADDPG([obs.obs_dim(0), obs.obs_dim(1)], agent_cfg(cfg, "ours"), device="cpu")
    torch.set_num_threads(1)
    ev = make_event(basin, scen[0], np.random.default_rng(0), train=False)
    raws = env.reset(ev, 0); obs.reset(); agent.reset()
    tf, tp = [], []
    for k in range(args.steps):
        t0 = time.perf_counter(); o, inf = obs.process(raws, env.t); t1 = time.perf_counter()
        a = agent.act(o, inf, env.t); t2 = time.perf_counter()
        raws, _, done = env.step(a, (inf[0]["risk"], inf[1]["risk"]), inf[1]["bel"])
        if k >= 20:
            tf.append(1e3 * (t1 - t0)); tp.append(1e3 * (t2 - t1))
        if done:
            raws = env.reset(ev, k); obs.reset(); agent.reset()
    # live generation (cache disabled)
    interp.cache_dir = "cache/llm_latency_tmp"
    os.makedirs(interp.cache_dir, exist_ok=True)
    from efmarl.llm.interpreter import build_prompt
    from efmarl.evidence.pipeline import RULES_TEXT
    gen, before = [], vars(interp.stats).copy()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for k in range(args.live):
        b = env.bulletins.items[k % len(env.bulletins.items)]
        sysm, user = build_prompt(f"loc{k}", "dam", RULES_TEXT, [b], cfg["horizon_h"])   # unique -> uncached
        t0 = time.perf_counter()
        for _agent in range(2):
            interp.sample(sysm, user + f"\n(agent {_agent})", cfg["llm"]["n_samples"])
        gen.append(time.perf_counter() - t0)
    after = vars(interp.stats)
    n_gen = after["calls"] - before["calls"]
    res = {
        "hardware": {"cpu": platform.processor() or platform.machine(),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "fusion_ms": {"mean": float(np.mean(tf)), "sd": float(np.std(tf)), "p95": float(np.percentile(tf, 95))},
        "policy_ms": {"mean": float(np.mean(tp)), "sd": float(np.std(tp)), "p95": float(np.percentile(tp, 95))},
        "llm_per_decision_step_s": {"mean": float(np.mean(gen)), "sd": float(np.std(gen)),
                                    "p95": float(np.percentile(gen, 95))},
        "llm_per_generation_s": (after["gen_seconds"] - before["gen_seconds"]) / max(n_gen, 1),
        "prompt_tokens_mean": (after["prompt_tokens"] - before["prompt_tokens"]) / max(n_gen, 1),
        "output_tokens_mean": (after["output_tokens"] - before["output_tokens"]) / max(n_gen, 1),
        "peak_gpu_memory_GB": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None,
        "n_samples_per_agent": cfg["llm"]["n_samples"],
    }
    os.makedirs("results/latency", exist_ok=True)
    yaml.safe_dump(res, open("results/latency/latency.yaml", "w"))
    print(yaml.safe_dump(res))


if __name__ == "__main__":
    main()
