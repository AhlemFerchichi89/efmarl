# Evidential Multi-Source Fusion for LLM-Guided MARL in Cooperative Flood Control

Code for the revised manuscript *"Evidential Multi-Source Fusion for LLM-Guided Multiagent
Reinforcement Learning in Cooperative Flood Control"* (Knowledge-Based Systems, revision).

> **Provenance.** This repository was re-implemented from the method description, parameter
> settings, baselines and metrics of the manuscript (Sections 3–4) and extended with all
> changes requested in the first review round (see `REVISION_MAP.md`). **All results of the
> revised manuscript are produced with this code**; the numbers of the original submission
> are not expected to be reproduced exactly.

## What is implemented

| Paper | Code |
|---|---|
| Frame Θ = {Safe, Alert, Critical}, mass functions, Bel/Pl, pignistic (Eqs. 2, 23, 38) | `src/efmarl/evidence/mass.py` |
| Forecast (Eq. 10), gauge (Eq. 11, upward closure), LLM text evidence (Eqs. 12–13) | `src/efmarl/evidence/sources.py` |
| Shafer discounting (14), conflict (15), PCR5 (16), Dempster / Yager / Murphy, cautious rule (20–22), mapping Γ (18–19) | `mass.py`, `fusion.py` |
| Risk index (24), credibility c = α_T(1 − K_T) (26), safety masks | `src/efmarl/evidence/pipeline.py` |
| Online reliability learning (38–41), action-independent reference | `src/efmarl/evidence/reliability.py` |
| Cascade simulator: mass balance (8), Muskingum routing (K = 4–12 h, X = 0.2), constraints (6–9), rewards (32–37) | `src/efmarl/env/` |
| Scenarios A–I (Table 1, Fig. 5), ensemble forecasts (K = 51), time-stamped bulletins | `src/efmarl/env/events.py`, `configs/basins/` |
| MADDPG + GRU actors, hybrid action with Gumbel-softmax, centralised critic, guidance loss (27–31) | `src/efmarl/agents/maddpg.py` |
| Baselines: RCO, MPC (LP), MADDPG, LLM-NE, MARLIN-Obs, MARLIN-Orig, BF, DDEF, FZF | `src/efmarl/baselines/`, `pipeline.py` |
| Qwen2.5-1.5B-Instruct interface: prompt, JSON schema, parsing, retries, cache | `src/efmarl/llm/interpreter.py` |
| Metrics (42–45), Brier, ECE, bootstrap, McNemar, Wilcoxon, Holm | `src/efmarl/eval/metrics.py` |
| All hyper-parameters of Section 4.2 | `configs/default.yaml` |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch + transformers for training / LLM
pip install -e .                         # or: export PYTHONPATH=src
pytest -q                                # fusion-maths unit tests
```

## Reproducing the experiments

1. **Data** – follow `data_prep/README.md` (ERA5, GloFAS/EFAS, USGS/USACE, LANUV, India-WRIS/CWC,
   GRanD; bulletin corpus). Replace every `VERIFY` value in `configs/basins/*.yaml` with authority data
   and set `extra.verified: true`.
2. **LLM interpretations** (GPU recommended, done once, cached in `cache/llm/`):
   `python scripts/precompute_llm.py` then `python scripts/calibrate_hedges.py`.
3. **Everything else**: `bash scripts/run_all.sh` (stages can be run separately; see the script).
4. **Tables**: `python scripts/make_tables.py --tag main` → `results/main/tables/`.

Compute budget (indicative): one training run (1,000 episodes, 240 steps) takes roughly
1–3 h on one GPU once the LLM cache is filled; the main comparison is 8 learned methods × 3
configurations × 5 seeds = 120 runs. Runs are independent and can be parallelised.

### Smoke test without GPU / LLM

```bash
python scripts/evaluate.py --methods rco mpc --n 4 --tag smoke --llm test
python scripts/fusion_quality.py --variants bf ddef full --n 3 --tag smoke --llm test
```
`--llm test` uses a keyword stand-in **for testing only**; it must never be used for reported results.
Without prepared data the simulator falls back to a synthetic hydrograph and prints a warning.

## Outputs released with the paper

* `runs/<tag>/<method>/<basin>/seed<k>/` – `config.yaml`, `results.csv` (per-episode training
  log: success, returns, actor/critic losses, noise, Gumbel temperature, learning rates),
  `validation.csv`, `best.pt`, `final.pt`, `llm_stats.yaml`
* `results/<tag>/episodes.csv` – every held-out test episode (source of Tables 2, 3, 8)
* `results/<tag>/fusion_quality.csv`, `results/<tag>/predictions/*.npz` – Table 4 / 7
* `results/llm/prompts.jsonl` and `cache/llm/**.json` – every prompt and raw Qwen response
* `results/latency/latency.yaml` – Table 6

## Licence

MIT (see `LICENSE`). Third-party data keep their own licences (Copernicus, NASA, USGS, USACE, JRC, GRanD).
