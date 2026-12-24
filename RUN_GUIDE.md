# Run guide (GPU server or Google Colab)

## 1. Set up (≈15 min)
```bash
git clone <your repository URL> efmarl && cd efmarl
pip install -r requirements.txt && pip install -e .
pytest -q                                   # 14 tests must pass
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct   # note the commit hash -> configs/default.yaml llm.revision
```
Colab: Runtime → GPU (T4 or better); mount Google Drive and keep `runs/`, `results/`, `cache/`
on Drive so nothing is lost if the session stops. Every script can be restarted.

## 2. Data (≈1–3 days, mostly waiting for portals)
Follow `data_prep/README.md`. Minimum to start: the three hourly reference hydrographs,
the bulletin corpora and verified reservoir parameters (`verified: true`).

## 3. LLM cache (≈2–6 h on one GPU)
```bash
python scripts/precompute_llm.py --episodes 300
python scripts/calibrate_hedges.py
```

## 4. Main experiments (parallelise across GPUs / Colab sessions)
```bash
# one job = one (method, basin, seed); 120 jobs for the main table
python scripts/train.py --method ours --basin rur --seed 0 --tag main
...
python scripts/evaluate.py --methods maddpg llm_ne marlin marlin_orig bf ddef fzf ours rco mpc --tag main
python scripts/make_tables.py --tag main
python scripts/fusion_quality.py --tag main --variants bf ddef full
```
Tip: start with `--episodes 200` on one basin to check learning curves before launching everything.

## 5. Revision experiments
Ablation, sensitivity, leave-one-basin-out and latency: stages 3–6 of `scripts/run_all.sh`.

## 6. What goes into the paper
Only numbers from `results/<tag>/tables/*` and `results/latency/latency.yaml`. Keep the whole
`runs/` and `results/` folders: they are the "original experimental records" requested by Reviewer 3.

## Suggested 14-day schedule
| Days | Task |
|---|---|
| 1–3 | data collection + verified basin parameters; LLM cache; quick 200-episode test |
| 3–8 | main comparison (120 runs) + MARLIN-Orig + FZF |
| 6–10 | ablation (11 variants) and leave-one-basin-out in parallel |
| 8–11 | sensitivity (3 seeds), fusion quality, latency |
| 11–13 | tables, figures, manuscript and response letter with the new numbers |
| 14 | final checks, repository online (anonymised link for reviewers), submission |

If the computation cannot finish in time, ask the editor for an extension (usually granted for
major revisions that require new experiments) rather than reporting partial results.
