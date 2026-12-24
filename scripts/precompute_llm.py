"""Generate (once) and cache every Qwen interpretation needed by the experiments.

Runs rule-curve episodes over the training distribution and all test scenarios,
records every distinct prompt, and generates N_s = 10 samples per prompt
(samples 0-4 serve the routine queries, 0-9 the on-request queries).
Writes results/llm/prompts.jsonl with the bulletin's issuing level and the
realised level (used by calibrate_hedges.py) and fills cache/llm/.

  python scripts/precompute_llm.py --episodes 300
"""
import argparse
import json
import os

import numpy as np

from common import BASINS, build, load_cfg, make_interpreter

from efmarl.baselines.rule_based import RuleCurve
from efmarl.env.events import make_event, training_scenario
from efmarl.eval.runner import ControllerPolicy, run_episode


class Recorder:
    def __init__(self, inner, env, basin_key, sink):
        self.inner, self.env, self.b, self.sink, self.seen = inner, env, basin_key, sink, set()
        self.stats = inner.stats

    def sample(self, system, user, n):
        b = self.env.bulletins.latest(self.env.t)
        key = (system, user)
        if key not in self.seen:
            self.seen.add(key)
            self.sink.write(json.dumps({"basin": self.b, "system": system, "user": user,
                                        "level_reported": b.level_reported if b else None,
                                        "level_true": b.level_true if b else None,
                                        "source": b.source if b else None}) + "\n")
            self.inner.sample(system, user, 10)
        return self.inner.sample(system, user, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--llm", default="qwen", choices=["qwen", "test"])
    args = ap.parse_args()
    cfg = load_cfg()
    inner = make_interpreter(cfg, args.llm)
    os.makedirs("results/llm", exist_ok=True)
    sink = open("results/llm/prompts.jsonl", "a")
    for b in BASINS:
        rec = Recorder(inner, None, b, sink)
        env, obs, scen, basin = build(b, "ours", cfg, rec)
        rec.env = env
        rng = np.random.default_rng(12345)
        events = [(training_scenario(rng), True) for _ in range(args.episodes)] + \
                 [(s, False) for s in scen for _ in range(5)]
        for k, (s, tr) in enumerate(events):
            ev = make_event(basin, s, rng, train=tr, test_jitter=not tr)
            run_episode(env, obs, ControllerPolicy(RuleCurve(env)), ev, seed=k, method="ours")
        print(b, "distinct prompts:", len(rec.seen), "generations so far:", inner.stats.calls)
    sink.close()


if __name__ == "__main__":
    main()
