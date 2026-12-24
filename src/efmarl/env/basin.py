"""Basin configuration and hydraulic building blocks.

Physics is simulated in normalised units, as in Section 4.1:
  * storage   s_i = V_i / V_active_i          (1.0 = top of active storage)
  * discharge q   = Q / Q_safe                (1.0 = safe channel capacity)
A flow q held for one hour changes s_i by kappa_i * q, with
  kappa_i = Q_safe * 3600 / V_active_i.
Water level is a monotone function of storage, so level thresholds are
expressed directly on normalised storage (h_warn, h_max = overtopping).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import yaml


@dataclass
class ReservoirCfg:
    name: str
    v_active_mm3: float          # active storage (Mm3)  -> GRanD / authority data
    q_max_m3s: float             # max release capacity at full level (m3/s)
    s_init: float = 0.55         # initial normalised storage
    s_warn: float = 0.80         # warning level  (h_warn)
    s_alert: float = 0.70        # Alert threshold of the frame
    s_crit: float = 0.90         # Critical threshold of the frame
    s_max: float = 1.00          # overtopping (h_max)
    s_min: float = 0.05          # dead storage (h_min)
    spill_exponent: float = 0.5  # Q_max(h) = q_max * (s/s_max)^exp


@dataclass
class BasinCfg:
    name: str
    event: str
    q_safe_m3s: float
    upstream: ReservoirCfg
    downstream: ReservoirCfg
    k_reach1_h: float            # Muskingum K, upstream dam -> downstream reservoir
    k_reach2_h: float            # Muskingum K, downstream dam -> control point
    x_musk: float = 0.2
    q_alert_ratio: float = 0.8   # downstream frame thresholds on Q_d / Q_safe
    q_crit_ratio: float = 1.0
    hydrograph_csv: str | None = None     # prepared by data_prep/
    bulletins_jsonl: str | None = None
    forecast_npz: str | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def kappa(self, r: ReservoirCfg) -> float:
        return self.q_safe_m3s * 3600.0 / (r.v_active_mm3 * 1e6)

    def qmax_norm(self, r: ReservoirCfg) -> float:
        return r.q_max_m3s / self.q_safe_m3s


def load_basin(path: str):
    """Returns (BasinCfg, list of scenario dicts)."""
    import warnings
    with open(path) as f:
        d = yaml.safe_load(f)
    scenarios = d.pop("scenarios", [])
    up = ReservoirCfg(**d.pop("upstream"))
    dn = ReservoirCfg(**d.pop("downstream"))
    b = BasinCfg(upstream=up, downstream=dn, **d)
    if not b.extra.get("verified", False):
        warnings.warn(f"{path}: physical parameters are marked VERIFY (approximate). "
                      "Replace them with authority / GRanD data before reporting results.")
    return b, scenarios


class MuskingumReach:
    """Muskingum routing with sub-reaches so that 2*K_sub*X <= dt (stability)."""

    def __init__(self, k_hours: float, x: float = 0.2, dt: float = 1.0):
        self.k_hours = k_hours          # = mean travel time (routing delay tau)
        n = max(1, math.ceil(2 * k_hours * x / dt))
        self.n = n
        k = k_hours / n
        den = 2 * k * (1 - x) + dt
        self.c0 = (dt - 2 * k * x) / den
        self.c1 = (dt + 2 * k * x) / den
        self.c2 = (2 * k * (1 - x) - dt) / den
        self.reset(0.0)

    def reset(self, q0: float):
        self.inflow = [q0] * self.n
        self.outflow = [q0] * self.n

    def step(self, q_in: float) -> float:
        q = q_in
        for j in range(self.n):
            o = self.c0 * q + self.c1 * self.inflow[j] + self.c2 * self.outflow[j]
            o = max(o, 0.0)
            self.inflow[j], self.outflow[j] = q, o
            q = o
        return q

    def clone(self) -> "MuskingumReach":
        c = MuskingumReach.__new__(MuskingumReach)
        c.__dict__ = {k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}
        return c
