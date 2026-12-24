"""Dempster-Shafer mass functions on the flood-state frame.

Frame of discernment (Eq. 2):  Theta = {Safe, Alert, Critical}.
Subsets are encoded as 3-bit masks:  bit0 = Safe, bit1 = Alert, bit2 = Critical.
A mass function is a numpy array of length 8 indexed by the mask; index 0 is
the empty set and index 7 (THETA) is the whole frame (explicit ignorance).

Implements: discounting (Eq. 14), conflict (Eq. 15), conjunctive, Dempster,
Yager, Murphy, PCR5 (Eq. 16), normalised cautious rule (Eqs. 20-21),
belief / plausibility (Eq. 23), pignistic transform (Eq. 38),
multivalued mappings (Eqs. 18-19) and the upward closure used by the revised
gauge evidence.
"""
from __future__ import annotations

import numpy as np

STATES = ("Safe", "Alert", "Critical")
SAFE, ALERT, CRIT = 1, 2, 4          # singleton masks
THETA = 7
N_SUB = 8
EPS = 1e-12

_POP = np.array([bin(a).count("1") for a in range(N_SUB)])


def card(a: int) -> int:
    return int(_POP[a])


def vacuous() -> np.ndarray:
    m = np.zeros(N_SUB)
    m[THETA] = 1.0
    return m


def from_dict(d: dict) -> np.ndarray:
    """{mask: mass} -> array (checked to sum to one)."""
    m = np.zeros(N_SUB)
    for a, v in d.items():
        m[a] += v
    if abs(m.sum() - 1.0) > 1e-9:
        raise ValueError(f"masses sum to {m.sum()}")
    return m


def label(a: int) -> str:
    if a == 0:
        return "{}"
    return "{" + ",".join(s for i, s in enumerate(STATES) if a >> i & 1) + "}"


def pretty(m: np.ndarray) -> str:
    return ", ".join(f"{label(a)}:{m[a]:.3f}" for a in range(N_SUB) if m[a] > 1e-6)


# ----------------------------------------------------------------- set functions
def bel(m: np.ndarray, a: int) -> float:
    return float(sum(m[b] for b in range(1, N_SUB) if b & ~a == 0))


def pl(m: np.ndarray, a: int) -> float:
    return float(sum(m[b] for b in range(1, N_SUB) if b & a))


def commonality(m: np.ndarray) -> np.ndarray:
    q = np.zeros(N_SUB)
    for a in range(N_SUB):
        q[a] = sum(m[b] for b in range(N_SUB) if a & ~b == 0)   # b ⊇ a
    return q


def mass_from_commonality(q: np.ndarray) -> np.ndarray:
    m = np.zeros(N_SUB)
    for a in range(N_SUB):
        m[a] = sum((-1) ** (card(b) - card(a)) * q[b] for b in range(N_SUB) if a & ~b == 0)
    return m


def pignistic(m: np.ndarray) -> np.ndarray:
    """BetP over the three singletons (Eq. 38, right)."""
    mm = normalise(m)
    p = np.zeros(3)
    for a in range(1, N_SUB):
        if mm[a] > 0:
            for i in range(3):
                if a >> i & 1:
                    p[i] += mm[a] / card(a)
    return p


def normalise(m: np.ndarray) -> np.ndarray:
    """Remove mass on the empty set by renormalisation (Dempster normalisation)."""
    k = m[0]
    if k <= EPS:
        out = m.copy()
        out[0] = 0.0
        return out
    if k >= 1 - EPS:
        return vacuous()
    out = m / (1 - k)
    out[0] = 0.0
    return out


# ----------------------------------------------------------------- operations
def discount(m: np.ndarray, alpha: float) -> np.ndarray:
    """Shafer discounting (Eq. 14): reliability alpha in [0, 1]."""
    out = alpha * m
    out[THETA] += 1.0 - alpha
    return out


def conjunctive(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Unnormalised conjunctive rule (mass on the empty set = conflict)."""
    out = np.zeros(N_SUB)
    for b in range(N_SUB):
        if m1[b] == 0:
            continue
        for c in range(N_SUB):
            if m2[c]:
                out[b & c] += m1[b] * m2[c]
    return out


def conflict(m1: np.ndarray, m2: np.ndarray) -> float:
    """Degree of conflict K (Eq. 15)."""
    return float(conjunctive(m1, m2)[0])


def dempster(m1, m2):
    return normalise(conjunctive(m1, m2))


def yager(m1, m2):
    out = conjunctive(m1, m2)
    out[THETA] += out[0]
    out[0] = 0.0
    return out


def murphy(m1, m2):
    """Murphy (2000): average the bodies of evidence, combine the average n-1 times."""
    avg = 0.5 * (m1 + m2)
    return dempster(avg, avg)


def pcr5(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Proportional conflict redistribution rule no. 5 for two sources (Eq. 16)."""
    out = conjunctive(m1, m2)
    out[0] = 0.0
    for a in range(1, N_SUB):
        for b in range(1, N_SUB):
            if a & b:
                continue
            x, y = m1[a], m2[b]
            if x + y > EPS and x * y > 0:
                # partial conflict x*y split back to A (from m1) and B (from m2)
                out[a] += x * x * y / (x + y)
                out[b] += y * y * x / (x + y)
    return out


# --------------------------------------------------------- cautious rule (Denoeux 2008)
def conjunctive_weights(m: np.ndarray) -> np.ndarray:
    """Canonical conjunctive weights w(A), A strict subset of Theta (Eq. 20).

    Requires a nondogmatic mass function (m(Theta) > 0)."""
    if m[THETA] <= 0:
        raise ValueError("cautious rule requires a nondogmatic mass function")
    q = commonality(m)
    lq = np.log(np.maximum(q, EPS))
    w = np.ones(N_SUB)
    for a in range(N_SUB - 1):           # A != Theta (empty set included)
        s = sum((-1) ** (card(b) - card(a)) * lq[b] for b in range(N_SUB) if a & ~b == 0)
        w[a] = np.exp(-s)
    w[THETA] = 1.0
    return w


def mass_from_weights(w: np.ndarray) -> np.ndarray:
    """q(B) = prod_{A not superset of B} w(A); then Moebius inversion."""
    q = np.ones(N_SUB)
    for b in range(N_SUB):
        for a in range(N_SUB - 1):
            if b & ~a:                   # B not a subset of A
                q[b] *= w[a]
    return mass_from_commonality(q)


def cautious(m1: np.ndarray, m2: np.ndarray, normalised: bool = True) -> np.ndarray:
    """Normalised cautious conjunctive rule (Eq. 21-22): w = min(w1, w2)."""
    w = np.minimum(conjunctive_weights(m1), conjunctive_weights(m2))
    m = mass_from_weights(w)
    m = np.clip(m, 0.0, None)
    m /= m.sum()
    return normalise(m) if normalised else m


RULES = {"pcr5": pcr5, "dempster": dempster, "yager": yager, "murphy": murphy,
         "cautious": cautious}


def combine(rule: str, m1, m2):
    return RULES[rule](m1, m2)


# ----------------------------------------------------------------- mappings
def push_forward(m: np.ndarray, gamma: dict[int, int]) -> np.ndarray:
    """Multivalued mapping Gamma: Theta1 -> 2^Theta2 (Eqs. 18-19).

    gamma maps singleton masks (SAFE, ALERT, CRIT) to subsets of Theta2."""
    out = np.zeros(N_SUB)
    for a in range(1, N_SUB):
        if m[a] == 0:
            continue
        img = 0
        for s in (SAFE, ALERT, CRIT):
            if a & s:
                img |= gamma[s]
        out[img] += m[a]
    return out


STATIC_GAMMA = {SAFE: SAFE | ALERT, ALERT: ALERT | CRIT, CRIT: CRIT}


def state_dependent_gamma(headroom_volume: float, upstream_surplus: float,
                          lateral_high: bool) -> dict[int, int]:
    """Revised mapping (Reviewer 3): an upstream Critical state only implies a
    downstream Critical state when the downstream storage headroom cannot
    absorb the expected upstream surplus volume."""
    g = dict(STATIC_GAMMA)
    if headroom_volume >= upstream_surplus:
        g[CRIT] = ALERT | CRIT
        if not lateral_high:
            g[ALERT] = SAFE | ALERT | CRIT
    return g


def upward_closure(a: int) -> int:
    """{omega : omega >= min(A)} on the ordered frame Safe < Alert < Critical."""
    for i in range(3):
        if a >> i & 1:
            return sum(1 << j for j in range(i, 3))
    return 0


def decision_quantities(m: np.ndarray, rho: float) -> dict:
    """Bel/Pl of Critical, ignorance u (Eq. 23) and risk index R (Eq. 24)."""
    b, p = bel(m, CRIT), pl(m, CRIT)
    return {"bel": b, "pl": p, "u": float(m[THETA]), "risk": rho * p + (1 - rho) * b}
