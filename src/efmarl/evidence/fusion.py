"""Intra-agent and inter-agent evidential fusion (Section 3.4)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import mass as M


@dataclass
class FusionConfig:
    within_rule: str = "pcr5"            # pcr5 | dempster | yager | murphy | cautious
    between_rule: str = "cautious"       # cautious | pcr5 | dempster | none
    order: str = "FG_T"                  # FG_T | FT_G | GT_F | dynamic
    text_numeric_rule: str | None = None  # None -> within_rule; "cautious" for the
                                          # dependence-aware variant (Reviewer 3)
    use_text: bool = True
    tc_hours: float = 12.0               # message decay T_c
    rho: float = 0.70


@dataclass
class AgentEvidence:
    raw: dict                            # undiscounted source masses {"F","G","T"}
    discounted: dict = field(default_factory=dict)
    m_num: np.ndarray | None = None
    m_loc: np.ndarray | None = None
    m_fused: np.ndarray | None = None
    k_text: float = 0.0


def _ordered_pairs(order, alpha):
    if order == "dynamic":                # two most reliable sources first
        ks = sorted(alpha, key=lambda k: -alpha[k])
        return ks[0], ks[1], ks[2]
    return {"FG_T": ("F", "G", "T"), "FT_G": ("F", "T", "G"),
            "GT_F": ("G", "T", "F")}[order]


def intra_agent(raw: dict, alpha: dict, cfg: FusionConfig) -> AgentEvidence:
    ev = AgentEvidence(raw=raw)
    srcs = ["F", "G"] + (["T"] if cfg.use_text and "T" in raw else [])
    ev.discounted = {k: M.discount(raw[k], alpha[k]) for k in srcs}
    d = ev.discounted
    m_num = M.combine(cfg.within_rule, d["F"], d["G"])
    ev.m_num = m_num
    if "T" not in d:
        ev.m_loc = m_num
        return ev
    ev.k_text = M.conflict(m_num, d["T"])          # K_{i,T}
    if cfg.order == "FG_T":
        rule_t = cfg.text_numeric_rule or cfg.within_rule
        ev.m_loc = M.combine(rule_t, m_num, d["T"])
    else:
        a, b, c = _ordered_pairs(cfg.order, alpha)
        first = M.combine(cfg.within_rule, d[a], d[b])
        ev.m_loc = M.combine(cfg.within_rule, first, d[c])
    return ev


def inter_agent(m_loc_1: np.ndarray, m_loc_2: np.ndarray, tau_hours: float,
                gamma: dict, cfg: FusionConfig) -> np.ndarray:
    """Map Agent-1 evidence to Agent-2 frame, discount for the routing delay,
    and combine with the (dependence-aware) cautious rule."""
    if cfg.between_rule == "none":
        return m_loc_2
    msg = M.push_forward(m_loc_1, gamma)
    msg = M.discount(msg, float(np.exp(-tau_hours / cfg.tc_hours)))
    return M.combine(cfg.between_rule, m_loc_2, msg)
