"""Flood events: hydrographs, scenario perturbations, ensemble forecasts and
time-stamped bulletins (Section 4.1, Table 1, Figure 5)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .basin import BasinCfg

EPISODE_HOURS = 240


@dataclass
class Scenario:
    id: str
    type: str                     # reference | forecast_scale | gauge_blackout |
                                  # uncoordinated_release | misleading_text |
                                  # degraded_text | compound
    params: dict = field(default_factory=dict)


@dataclass
class Event:
    """Exogenous forcing of one episode, normalised by Q_safe."""
    q_in1: np.ndarray             # inflow to the upstream reservoir
    q_lat: np.ndarray             # lateral / tributary inflow to the downstream reservoir
    q_loc: np.ndarray             # unregulated local flow at the control point
    peak_hour: int
    scenario: Scenario
    shift_h: int = 0
    scale: float = 1.0
    synthetic: bool = False


# ------------------------------------------------------------------ hydrographs
def load_reference(basin: BasinCfg, root: str = ".") -> tuple[pd.DataFrame, bool]:
    """Reference hydrograph prepared by data_prep/build_hydrographs.py
    (columns: hour, q_in1, q_lat, q_loc  in m3/s, hourly, 240 rows)."""
    if basin.hydrograph_csv and os.path.exists(os.path.join(root, basin.hydrograph_csv)):
        df = pd.read_csv(os.path.join(root, basin.hydrograph_csv))
        return df, False
    # ---- SYNTHETIC fallback: only for smoke tests; NEVER for reported results
    t = np.arange(EPISODE_HOURS)

    def pulse(peak_t, peak_q, k=6.0, theta=8.0):
        x = np.clip(t - (peak_t - k * theta), 0, None)
        g = x ** (k - 1) * np.exp(-x / theta)
        return peak_q * g / g.max()

    qs = basin.q_safe_m3s
    df = pd.DataFrame({"hour": t,
                       "q_in1": 0.08 * qs + pulse(110, 1.25 * qs),
                       "q_lat": 0.04 * qs + pulse(118, 0.35 * qs),
                       "q_loc": 0.03 * qs + pulse(124, 0.20 * qs)})
    return df, True


def _perturb(x: np.ndarray, scale: float, shift: int) -> np.ndarray:
    base = float(np.min(x))
    y = base + (x - base) * scale
    if shift > 0:
        y = np.concatenate([np.full(shift, y[0]), y[:-shift]])
    elif shift < 0:
        y = np.concatenate([y[-shift:], np.full(-shift, y[-1])])
    return y


def make_event(basin: BasinCfg, scenario: Scenario, rng: np.random.Generator,
               train: bool, root: str = ".", test_jitter: bool = False) -> Event:
    df, synthetic = load_reference(basin, root)
    qs = basin.q_safe_m3s
    q1, ql, qc = (df[c].to_numpy(float) / qs for c in ("q_in1", "q_lat", "q_loc"))
    scale, shift = 1.0, 0
    if train:   # training episodes: peak scaling +-30 %, timing shift +-12 h
        scale = float(rng.uniform(0.7, 1.3))
        shift = int(rng.integers(-12, 13))
    elif test_jitter:   # held-out test events: small jitter, disjoint seeds
        scale = float(rng.uniform(0.9, 1.1))
        shift = int(rng.integers(-6, 7))
    q1, ql, qc = (_perturb(x, scale, shift) for x in (q1, ql, qc))
    if scenario.type == "compound":
        d = int(scenario.params.get("second_peak_delay", 72))
        r = float(scenario.params.get("ratio", 0.8))
        for x in (q1, ql, qc):
            base = x.min()
            x += r * np.concatenate([np.zeros(d), (x - base)[:-d]])
    peak = int(np.argmax(q1 + ql + qc))
    return Event(q1, ql, qc, peak, scenario, shift, scale, synthetic)


def training_scenario(rng: np.random.Generator) -> Scenario:
    """Training distribution (Section 4.1.1, revised): the same perturbation
    FAMILIES as the test scenarios, with randomly drawn parameters, so that the
    exact test perturbations (Table 1) are never seen during training."""
    kind = rng.choice(["reference", "forecast_scale", "gauge_blackout", "uncoordinated_release",
                       "misleading_text", "degraded_text", "compound"],
                      p=[0.30, 0.15, 0.10, 0.10, 0.10, 0.10, 0.15])
    p: dict = {}
    if kind == "forecast_scale":
        p = {"factor": float(rng.choice([rng.uniform(0.35, 0.45), rng.uniform(0.65, 0.95)]))}
    elif kind == "gauge_blackout":
        p = {"hours_before_peak": int(rng.integers(10, 70)), "duration": int(rng.integers(12, 30))}
    elif kind == "uncoordinated_release":
        p = {"hours": int(rng.integers(2, 5)), "start_before_peak": int(rng.integers(6, 48))}
    elif kind in ("misleading_text", "degraded_text"):
        p = {"start_before_peak": int(rng.integers(24, 96)), "duration": int(rng.integers(24, 72)), "levels": 1}
    elif kind == "compound":
        p = {"second_peak_delay": int(rng.integers(36, 60)), "ratio": float(rng.uniform(0.4, 0.7))}
    return Scenario("train", str(kind), p)


# ------------------------------------------------------------------ forecasts
class EnsembleForecaster:
    """51-member inflow ensemble issued every `issue_every` hours.

    If real EFAS/GloFAS reforecasts are prepared (forecast_npz) they are used;
    otherwise members are generated around the realised inflow with
    lead-dependent multiplicative log-normal error (AR(1) across leads).
    Scenario B/G scale the ensemble (biased forecast mean, Fig. 5)."""

    def __init__(self, event: Event, horizon=48, members=51, sigma=0.35,
                 issue_every=6, rng=None):
        self.ev, self.H, self.K = event, horizon, members
        self.sigma, self.every = sigma, issue_every
        self.rng = rng or np.random.default_rng()
        self.factor = 1.0
        if event.scenario.type == "forecast_scale":
            self.factor = float(event.scenario.params["factor"])
        self._cache: dict[int, dict] = {}

    def issue_time(self, t: int) -> int:
        return (t // self.every) * self.every

    def ensemble(self, t_issue: int) -> dict:
        if t_issue in self._cache:
            return self._cache[t_issue]
        L = self.H
        idx = np.clip(np.arange(t_issue, t_issue + L + 1), 0, len(self.ev.q_in1) - 1)
        lead = np.arange(L + 1) / L
        z = np.zeros((self.K, L + 1))
        eps = self.rng.standard_normal((self.K, L + 1))
        for j in range(1, L + 1):
            z[:, j] = 0.9 * z[:, j - 1] + np.sqrt(1 - 0.81) * eps[:, j]
        mult = self.factor * np.exp(self.sigma * np.sqrt(lead) * z - 0.5 * (self.sigma ** 2) * lead)
        out = {k: getattr(self.ev, k)[idx][None, :] * mult for k in ("q_in1", "q_lat", "q_loc")}
        self._cache[t_issue] = out
        return out


# ------------------------------------------------------------------ bulletins
LEVEL_TEXT = {
    2: ("FLOOD WARNING", "Severe flooding {h} within the next {lead} hours. Water levels at {station} "
                         "are forecast to exceed the danger level. Low-lying areas downstream of {dam} "
                         "should prepare for evacuation."),
    1: ("FLOOD WATCH", "Rising water levels {h}. Minor to moderate flooding is possible at {station} "
                       "within the next {lead} hours. Operators of {dam} should remain alert."),
    0: ("FLOOD STATEMENT", "No significant flooding {h}. Water levels at {station} are expected to "
                           "remain below warning thresholds over the next {lead} hours."),
}
HEDGE_TEXT = {"certain": "is expected", "likely": "is likely", "possible": "may occur",
              "unclear": "cannot be ruled out, but the situation remains unclear"}


@dataclass
class Bulletin:
    hour: int
    text: str
    level_reported: int
    level_true: int
    source: str = "template"


class BulletinFeed:
    """Time-stamped bulletins. Only bulletins with issue time <= t are visible
    at decision step t (no temporal leakage; Reviewer 3)."""

    def __init__(self, basin: BasinCfg, event: Event, true_levels: np.ndarray,
                 every=6, horizon=48, rng=None, root="."):
        self.rng = rng or np.random.default_rng()
        sc = event.scenario
        self.items: list[Bulletin] = []
        real = []
        if basin.bulletins_jsonl and os.path.exists(os.path.join(root, basin.bulletins_jsonl)):
            with open(os.path.join(root, basin.bulletins_jsonl)) as f:
                real = [json.loads(line) for line in f if line.strip()]
        win = self._window(sc, event.peak_hour)
        for h in range(0, len(event.q_in1), every):
            lvl = int(true_levels[min(len(true_levels) - 1, h)])
            rep = lvl
            if sc.type == "misleading_text" and win[0] <= h < win[1]:
                rep = 0                                        # "Safe"
            elif sc.type == "degraded_text" and win[0] <= h < win[1]:
                rep = max(0, lvl - int(sc.params.get("levels", 1)))
            txt = None
            if real and rep == lvl:                            # real text when unperturbed
                cands = [r for r in real if abs(r["hour"] + event.shift_h - h) < every]
                if cands:
                    txt = cands[0]["text"]
            src = "historical" if txt else "template"
            if txt is None:
                lead = horizon if rep == 0 else 6 * int(self.rng.integers(2, horizon // 6 + 1))
                hedge = self.rng.choice(list(HEDGE_TEXT), p=[0.35, 0.35, 0.2, 0.1])
                head, body = LEVEL_TEXT[rep]
                txt = f"{head} ({basin.name}): " + body.format(
                    h=HEDGE_TEXT[hedge], lead=lead, station=basin.extra.get("station", "the control point"),
                    dam=basin.upstream.name)
            self.items.append(Bulletin(h, txt, rep, lvl, src))

    @staticmethod
    def _window(sc: Scenario, peak: int):
        start = peak - int(sc.params.get("start_before_peak", 72))
        return start, start + int(sc.params.get("duration", 96))

    def latest(self, t: int) -> Bulletin | None:
        vis = [b for b in self.items if b.hour <= t]
        return vis[-1] if vis else None

    def since(self, t_prev: int, t: int) -> list[Bulletin]:
        return [b for b in self.items if t_prev < b.hour <= t]
