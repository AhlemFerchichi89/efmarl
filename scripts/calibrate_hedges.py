"""Fit the hedge-confidence table zeta(h) (Eq. 12) - leave-one-basin-out.

zeta(h) = proportion of LLM samples with hedge label h whose most-supported
state agrees with the realised level of the bulletin, estimated ONLY on
bulletins of the two other basins (no information from the test basin).
Writes configs/zeta_<basin>.yaml and prints the table for Appendix A.3.

  python scripts/calibrate_hedges.py
"""
import json
from collections import defaultdict

import yaml

from common import BASINS, load_cfg, make_interpreter

from efmarl.evidence import mass as M
from efmarl.evidence.sources import FOCAL_KEYS

LEVEL_MASK = {0: M.SAFE, 1: M.ALERT, 2: M.CRIT}


def agrees(support, level):
    best = max(support, key=lambda k: support[k])
    return bool(FOCAL_KEYS[best] & LEVEL_MASK[level]) and best != "Unknown"


def main():
    cfg = load_cfg()
    interp = make_interpreter(cfg, "qwen")
    recs = [json.loads(line) for line in open("results/llm/prompts.jsonl")]
    stats = {b: defaultdict(lambda: [0, 0]) for b in BASINS}
    for r in recs:
        if r["level_true"] is None:
            continue
        parsed, _ = interp.sample(r["system"], r["user"], cfg["llm"]["n_samples"])
        for p in parsed:
            c = stats[r["basin"]][p["hedge"]]
            c[0] += agrees(p["support"], r["level_true"]); c[1] += 1
    for test in BASINS:
        tab, counts = {}, {}
        for h in ("certain", "likely", "possible", "unclear"):
            ok = sum(stats[b][h][0] for b in BASINS if b != test)
            n = sum(stats[b][h][1] for b in BASINS if b != test)
            tab[h] = round((ok + 1) / (n + 2), 3)          # Laplace smoothing, keeps zeta in (0, 1]
            counts[h] = n
        yaml.safe_dump({"zeta": tab, "n_samples_per_hedge": counts, "fitted_on": [b for b in BASINS if b != test]},
                       open(f"configs/zeta_{test}.yaml", "w"))
        print(test, tab, counts)


if __name__ == "__main__":
    main()
