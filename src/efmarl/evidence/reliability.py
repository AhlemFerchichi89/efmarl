"""Online reliability learning (Section 3.7, Eqs. 38-41).

Revision (Reviewers 1, 3, 5): sources are scored against an ACTION-INDEPENDENT
reference outcome by default:

    reference = "counterfactual": most severe state within [t, t+H] obtained by
        routing the realised (exogenous, measured) inflows through the reservoir
        model under the release assumption used to build the evidence at t
        (release held fixed).  Measures hydrological prediction accuracy only.
    reference = "realised": the controlled outcome (original formulation, kept
        for the comparison requested by the reviewers).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .mass import CRIT, ALERT, SAFE, pignistic

_IDX = {SAFE: 0, ALERT: 1, CRIT: 2}


class ReliabilityLearner:
    def __init__(self, sources=("F", "G", "T"), alpha_init=0.95, alpha_min=0.05,
                 alpha_max=0.95, lr=0.05, horizon=48, fixed=False):
        self.alpha = {k: float(alpha_init) for k in sources}
        self.amin, self.amax, self.lr = alpha_min, alpha_max, lr
        self.H = horizon
        self.fixed = fixed
        self.pending: deque = deque()

    def record(self, t: int, raw_masses: dict[str, np.ndarray]):
        """Store the undiscounted mass functions produced at time t."""
        if not self.fixed:
            self.pending.append((t, {k: v.copy() for k, v in raw_masses.items()}))

    def ready(self, t_now: int):
        """Yield the time stamps whose outcome window [t, t+H] has closed."""
        out = []
        while self.pending and self.pending[0][0] + self.H <= t_now:
            out.append(self.pending.popleft())
        return out

    def update(self, masses: dict[str, np.ndarray], ref_state: int) -> dict:
        """One gradient step per source (Eqs. 38-41). ref_state: singleton mask."""
        grads = {}
        y = np.zeros(3)
        y[_IDX[ref_state]] = 1.0
        for k, m in masses.items():
            if k not in self.alpha:
                continue
            betp = pignistic(m)
            a = self.alpha[k]
            betp_a = a * betp + (1 - a) / 3.0
            g = 2.0 * float(np.sum((betp_a - y) * (betp - 1.0 / 3.0)))
            self.alpha[k] = float(np.clip(a - self.lr * g, self.amin, self.amax))
            grads[k] = g
        return grads

    @staticmethod
    def brier(m: np.ndarray, alpha: float, ref_state: int) -> float:
        y = np.zeros(3)
        y[_IDX[ref_state]] = 1.0
        betp_a = alpha * pignistic(m) + (1 - alpha) / 3.0
        return float(np.sum((betp_a - y) ** 2))
