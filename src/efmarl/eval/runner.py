"""Episode runner shared by training, evaluation and the fusion-quality study."""
from __future__ import annotations

import numpy as np

from ..evidence import mass as M
from ..evidence.pipeline import MARLIN_TEMPLATES

_IDX = {M.SAFE: 0, M.ALERT: 1, M.CRIT: 2}


def run_episode(env, observer, policy, event, seed, *, explore=False, on_transition=None,
                lambda4=1.0, method="ours", record_beliefs=False):
    """policy.act(obs, infos, t, explore) -> [(a, iota), (a, iota)]
    on_transition(o, a, r, o_next, done, infos) is called for learning agents."""
    raws = env.reset(event, seed)
    observer.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    base_lambdas = env.cfg.lambdas
    obs, infos = observer.process(raws, env.t)
    stats = {"requests": [0, 0], "steps": 0, "du_after_request": [], "alpha": [], "beliefs": []}
    pending = None
    done = False
    while not done:
        t = env.t
        acts = policy.act(obs, infos, t, explore)
        acts = [(a, int(iota) if infos[i].get("allow_request", True) else 0) for i, (a, iota) in enumerate(acts)]
        for i, (_, iota) in enumerate(acts):
            observer.note_action(i, iota)
            stats["requests"][i] += iota
        if method == "marlin_orig":                     # template-driven reward shaping
            k2, k5 = MARLIN_TEMPLATES[infos[1].get("template", "flood")]
            lam = list(base_lambdas); lam[1] *= k2; lam[4] *= k5
            env.cfg.lambdas = tuple(lam)
        risk = (infos[0].get("risk", 0.0), infos[1].get("risk", 0.0))
        raws, rewards, done = env.step(acts, risk=risk, bel2=infos[1].get("bel", 0.0))
        env.cfg.lambdas = base_lambdas
        obs_next, infos_next = observer.process(raws, env.t)
        # R_info (Eq. 35): computed after the refreshed evidence of t+1 is fused
        for i, (_, iota) in enumerate(acts):
            if iota:
                du = infos[i].get("u", 0.0) - infos_next[i].get("u", 0.0)
                rewards[i] += -env.cfg.c_info + lambda4 * du
                stats["du_after_request"].append(du)
        if on_transition is not None:
            on_transition(obs, acts, rewards, obs_next, done, infos)
        if record_beliefs and "m" in infos[0]:
            stats["beliefs"].append((t, [M.pignistic(infos[i]["m"]) for i in range(2)],
                                     [infos[i]["u"] for i in range(2)]))
        if "alpha" in infos[0]:
            stats["alpha"].append((t, infos[0]["alpha"], infos[1]["alpha"]))
        obs, infos = obs_next, infos_next
        stats["steps"] += 1
    met = env.episode_metrics()
    met["request_rate"] = sum(stats["requests"]) / (2 * max(stats["steps"], 1))
    met["du_after_request"] = float(np.mean(stats["du_after_request"])) if stats["du_after_request"] else 0.0
    return met, stats


def fused_predictions(env, stats, mode="realised"):
    """(p, y) pairs for Brier / ECE against the worst-case state over [t, t+H]."""
    P, Y = [], []
    H = env.cfg.horizon
    for t, ps, _ in stats["beliefs"]:
        if t + H >= len(env.hist["qd"]):
            break
        ref = env.reference_state(t, mode)
        for i in range(2):
            P.append(ps[i]); Y.append(_IDX[ref[i]])
    return np.array(P), np.array(Y)


class ControllerPolicy:
    """Adapter for RCO / MPC."""

    def __init__(self, controller):
        self.c = controller

    def reset(self):
        self.c.reset()

    def act(self, obs, infos, t, explore=False):
        return self.c.act(t)
