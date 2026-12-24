"""Construction of the three evidence sources (Section 3.3).

All sources describe the SAME target variable (revision, Reviewer 5 C1):
    omega*_t = most severe flood state within the window [t, t + H].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mass import ALERT, CRIT, SAFE, THETA, N_SUB, upward_closure, vacuous

FOCAL_KEYS = {"Safe": SAFE, "Alert": ALERT, "Critical": CRIT,
              "Alert_or_Critical": ALERT | CRIT, "Unknown": THETA}
HEDGES = ("certain", "likely", "possible", "unclear")


@dataclass
class Thresholds:
    """Operational warning thresholds of the monitored indicator
    (reservoir level for Agent 1, downstream flow / level for Agent 2)."""
    alert: float
    critical: float

    def state(self, x: float) -> int:
        if x >= self.critical:
            return CRIT
        if x >= self.alert:
            return ALERT
        return SAFE

    def compatible(self, lo: float, hi: float) -> int:
        """Mask of states whose interval I_omega intersects [lo, hi]."""
        a = 0
        if lo < self.alert:
            a |= SAFE
        if hi >= self.alert and lo < self.critical:
            a |= ALERT
        if hi >= self.critical:
            a |= CRIT
        return a


# --------------------------------------------------------------- forecast (Eq. 10)
def forecast_mass(member_peaks: np.ndarray, thr: Thresholds, n0: float) -> np.ndarray:
    """member_peaks: predicted peak indicator of each ensemble member over
    [t, t+H] when routed under the *current release held fixed*."""
    m = np.zeros(N_SUB)
    k = len(member_peaks)
    if k == 0:
        return vacuous()
    for x in member_peaks:
        m[thr.state(float(x))] += 1.0
    m /= (k + n0)
    m[THETA] += n0 / (k + n0)
    return m


# --------------------------------------------------------------- gauge (Eq. 11, revised)
def gauge_mass(y: float | None, delta: float, thr: Thresholds, r_g: float,
               upward: bool = True) -> np.ndarray:
    """Gauge evidence. A missing / flagged reading (y is None or r_g = 0) gives
    the vacuous mass function.  With upward=True the compatible set is replaced
    by its upward closure, because the current level is only a lower bound on
    the most severe state within [t, t+H]."""
    if y is None or r_g <= 0 or not np.isfinite(y):
        return vacuous()
    a = thr.compatible(y - delta, y + delta)
    if upward:
        a = upward_closure(a)
    m = np.zeros(N_SUB)
    m[a] += r_g
    m[THETA] += 1.0 - r_g
    return m


# --------------------------------------------------------------- text (Eqs. 12-13)
def _normalised_vector(scores: dict) -> np.ndarray:
    v = np.array([max(0.0, min(1.0, float(scores.get(k, 0.0)))) for k in FOCAL_KEYS])
    s = v.sum()
    return v / s if s > 0 else v


def text_mass(samples: list[dict], zeta: dict[str, float], use_sc: bool = True) -> tuple[np.ndarray, dict]:
    """samples: parsed LLM outputs, each {"support": {...}, "hedge": str}.

    Returns the textual mass function and diagnostics.
    Failure handling (Appendix A.3): invalid samples are dropped upstream;
    if no valid sample remains, or all scores are zero, the mass is vacuous."""
    vecs, conf = [], []
    for s in samples:
        v = _normalised_vector(s.get("support", {}))
        if v.sum() == 0:
            continue
        vecs.append(v)
        conf.append(zeta.get(s.get("hedge", "unclear"), zeta["unclear"]))
    if not vecs:
        return vacuous(), {"valid": 0, "delta_sc": 1.0, "zeta_bar": 0.0}
    V = np.vstack(vecs)
    s_bar = V.mean(axis=0)
    # self-consistency dispersion: mean total-variation distance (vectors normalised)
    delta_sc = float(np.mean(0.5 * np.abs(V - s_bar).sum(axis=1))) if use_sc else 0.0
    zeta_bar = (1.0 - delta_sc) * float(np.mean(conf))
    m = np.zeros(N_SUB)
    keys = list(FOCAL_KEYS.values())
    non_theta = [i for i, a in enumerate(keys) if a != THETA]
    denom = s_bar.sum()                      # sum over all focal sets (Eq. 13)
    if denom <= 0:
        return vacuous(), {"valid": len(vecs), "delta_sc": delta_sc, "zeta_bar": 0.0}
    for i in non_theta:
        m[keys[i]] += zeta_bar * s_bar[i] / denom
    m[THETA] = 1.0 - m.sum()
    return m, {"valid": len(vecs), "delta_sc": delta_sc, "zeta_bar": zeta_bar}


def age_discount_factor(age_hours: float, tau_text: float) -> float:
    """Textual masses are discounted by bulletin age (T = 12 h)."""
    return float(np.exp(-max(age_hours, 0.0) / tau_text))
