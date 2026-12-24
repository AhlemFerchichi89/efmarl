# Reviewer comments → code

| Comment | Change | Where / switch |
|---|---|---|
| R5-C1 common horizon | all sources describe the most severe state in [t, t+H]; gauge mass on the upward closure; prompt asks for the H-hour window | `sources.gauge_mass(upward=True)`, `evidence.gauge_upward_closure`, `llm/interpreter.SYSTEM_PROMPT` |
| R1-C3, R3, R5-C2 endogeneity | reliability scored against the action-independent counterfactual outcome (realised inflows, release held fixed) | `env.reference_state(mode="counterfactual")`, `reliability.reference` (`realised` = original) |
| R1-C1 Table 3 | zero-inflated summaries on the same pooled episodes, automatic consistency check | `eval/metrics.zero_inflated_summary`, `scripts/make_tables.py` |
| R1-C2, R3 LLM role / real inference | live Qwen2.5-1.5B generation with on-disk cache of every raw response; latency reported separately | `llm/interpreter.QwenInterpreter`, `scripts/latency.py` |
| R1-C4, R3 information seeking | routine evidence on schedule (gauges every 3 h, forecasts and bulletins every 6 h); a request gives off-schedule gauge, fresh forecast and N_s = 10 re-analysis; Hold-only and No-info controls | `EnvCfg.gauge_every`, `decision.request_gives_evidence`, `decision.info_action` |
| R3 safety of deferral | masks on Bel ≥ β_hard, Pl ≥ β_pl, h ≥ h_warn, fast-rising inflow, N_max | `BaseObserver.allow_request` |
| R1-C5 fuzzy baseline | FZF: Gaussian memberships + Takagi–Sugeno rules (after Yao et al., 2025) | `pipeline.FuzzyObserver` |
| R1-C7, R3 hard vs soft constraints | spillway/ramping enforced by action bounds; dam safety, downstream capacity, absorption reported as violation rates | `env.step`, `make_tables.py` (table_violations) |
| R3, R5-C3 MARLIN fairness | MARLIN-Orig (template-driven reward shaping) and MARLIN-Obs | `pipeline.MARLIN_TEMPLATES`, `runner.run_episode(method="marlin_orig")` |
| R3, R5-C4 control ablation | every variant retrained and evaluated with η, E_peak, T_unsafe, R_peak, C_ctrl | `scripts/run_all.sh` stage 3 |
| R3 PCR5 order | FG_T, FT_G, GT_F, dynamic (most reliable first) | `evidence.order` |
| R3 within-agent dependence | numeric state removed from the prompt; optional cautious rule between text and numeric evidence | `evidence.prompt_includes_numeric`, `evidence.text_numeric_rule` |
| R3 mapping Γ | state-dependent mapping using downstream headroom vs upstream surplus | `evidence.mapping=state_dependent`, `mass.state_dependent_gamma` |
| R3 hedge calibration | leave-one-basin-out fit of ζ(h) | `scripts/calibrate_hedges.py` |
| R3 invalid LLM outputs | retries, missing fields → 0 / "unclear", vacuous mass if no valid sample, normalised score vectors for δ_sc | `llm/interpreter.parse_output`, `sources.text_mass` |
| R3 temporal leakage | bulletins visible only if issue hour ≤ t; corpus builder keeps issued warnings only | `events.BulletinFeed`, `data_prep/build_bulletins.py` |
| R3 data partitioning | training: same perturbation families, random parameters, seeds 0–4; validation seeds 1000+; test seeds 100000+ (identical across methods) | `events.training_scenario`, `default.yaml` |
| R3, R4 generalisation | leave-one-basin-out training / testing | `scripts/run_all.sh` stage 5 |
| R4-C1 sensitivity | one-at-a-time grid incl. uniform ζ and no self-consistency | `scripts/sensitivity.py` |
| R3 statistics | per-seed SD, McNemar / Wilcoxon with Holm correction | `scripts/make_tables.py` |
| R3, R4 reproducibility | runs directory, CSV logs, checkpoints, prompts and raw responses | `README.md` |
| R5-C5 remote sensing | flood maps rebuilt in Earth Engine (Sentinel-1, GFD-MODIS, JRC GSW) | `gee/flood_maps.js` |
