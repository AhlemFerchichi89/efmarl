"""Shared helpers: configuration loading with overrides and object factories."""
from __future__ import annotations

import copy
import os
import sys
import warnings

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from efmarl.env.basin import load_basin                       # noqa: E402
from efmarl.env.cascade import CascadeEnv, EnvCfg             # noqa: E402
from efmarl.env.events import Scenario                         # noqa: E402
from efmarl.evidence.fusion import FusionConfig                # noqa: E402
from efmarl.evidence.pipeline import EvidenceSettings, make_observer  # noqa: E402

BASINS = {"rur": "configs/basins/rur_2021.yaml",
          "periyar": "configs/basins/periyar_2018.yaml",
          "cumberland": "configs/basins/cumberland_2010.yaml"}
LEARNED = ["maddpg", "llm_ne", "marlin", "marlin_orig", "bf", "ddef", "fzf", "ours"]
FIXED = ["rco", "mpc"]


def load_cfg(path="configs/default.yaml", overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides:                       # --set evidence.within_rule=yager
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def make_interpreter(cfg, kind="qwen"):
    from efmarl.llm.interpreter import KeywordTestInterpreter, QwenInterpreter
    if kind == "test":
        warnings.warn("KeywordTestInterpreter is for smoke tests only - never report its results.")
        return KeywordTestInterpreter()
    L = cfg["llm"]
    return QwenInterpreter(L["model"], L["revision"], L["temperature"], L["top_p"], L["max_new_tokens"],
                           L["max_retries"], L["cache_dir"])


def build(basin_key, method, cfg, interpreter):
    basin, scen = load_basin(BASINS[basin_key])
    ev, dc, rc = cfg["evidence"], cfg["decision"], cfg["reliability"]
    env = CascadeEnv(basin, EnvCfg(horizon=cfg["horizon_h"], dq_frac=cfg["dq_frac"],
                                   gauge_every=ev["gauge_every_h"], forecast_every=ev["forecast_every_h"],
                                   bulletin_every=ev["bulletin_every_h"], lambdas=tuple(dc["lambdas"]),
                                   beta_th=dc["beta_th"], c_info=dc["c_info"],
                                   request_gives_evidence=dc.get("request_gives_evidence", True)))
    zeta = cfg["llm"].get("zeta") or {}
    zfile = f"configs/zeta_{basin_key}.yaml"            # leave-one-basin-out calibration
    if os.path.exists(zfile):
        with open(zfile) as f:
            zeta = yaml.safe_load(f)["zeta"]
    if not zeta or any(v is None for v in zeta.values()):
        warnings.warn("hedge calibration table not fitted yet (run scripts/calibrate_hedges.py); "
                      "using provisional values")
        zeta = None
    if cfg["llm"].get("zeta_uniform"):                   # sensitivity: uncalibrated hedges
        zeta = {h: 1.0 for h in ("certain", "likely", "possible", "unclear")}
    zs = cfg["llm"].get("zeta_scale")                      # NEW - sensitivity: +-20 % perturbation of the table
    if zs not in (None, 1, 1.0):                                                              # NEW
        base = zeta or {"certain": 0.9, "likely": 0.75, "possible": 0.5, "unclear": 0.25}     # NEW
        zeta = {h: float(min(1.0, max(0.01, v * float(zs)))) for h, v in base.items()}        # NEW
    st = EvidenceSettings(n0=ev["n0"], r_gauge=ev["r_gauge"], gauge_upward=ev["gauge_upward_closure"],
                          text_tau_h=ev["text_age_tau_h"], horizon=cfg["horizon_h"],
                          n_samples=cfg["llm"]["n_samples"], n_samples_request=cfg["llm"]["n_samples_on_request"],
                          prompt_numeric=ev["prompt_includes_numeric"], rho=dc["rho"], beta_hard=dc["beta_hard"],
                          beta_pl=dc["beta_pl"], n_max_requests=dc["n_max_requests"],
                          physical_masks=dc["physical_masks"], rising_rate=dc["rising_rate"],
                          mapping=ev["mapping"], zeta=zeta,
                          use_self_consistency=ev.get("self_consistency", True))
    fus = FusionConfig(within_rule=ev["within_rule"], between_rule=ev["between_rule"], order=ev["order"],
                       text_numeric_rule=ev["text_numeric_rule"], use_text=ev.get("use_text", True),
                       tc_hours=ev["message_tc_h"], rho=dc["rho"])
    obs = make_observer(method, env, interpreter, st, fus, rc)
    obs.credibility = dc.get("credibility", True)
    scenarios = [Scenario(s["id"], s["type"], s.get("params", {})) for s in scen]
    return env, obs, scenarios, basin


def agent_cfg(cfg, method):
    from efmarl.agents.maddpg import AgentCfg
    a = copy.deepcopy(cfg["agent"])
    a.pop("critic_input", None)
    a["actor_fc"], a["critic_fc"] = tuple(a["actor_fc"]), tuple(a["critic_fc"])
    a["lambda_g"] = cfg["decision"]["lambda_g"]
    a["episodes"] = cfg["episodes"]
    a["use_info_action"] = cfg["decision"].get("info_action", True)
    return AgentCfg(**a)
