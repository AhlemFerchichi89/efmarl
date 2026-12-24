"""Two-reservoir cascade environment (Sections 3.1-3.2, Eqs. 4-9)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..evidence.sources import Thresholds
from .basin import BasinCfg, MuskingumReach
from .events import BulletinFeed, EnsembleForecaster, Event, EPISODE_HOURS


@dataclass
class EnvCfg:
    horizon: int = 48                 # H
    dq_frac: float = 0.05             # ramping limit: 0.05 * Q_max per step
    gauge_every: int = 3              # routine telemetry interval (h)  [revised; 1 = original]
    forecast_every: int = 6           # ensemble issue interval (h)
    bulletin_every: int = 6           # bulletin issue interval (h)
    gauge_delta: float = 0.01         # measurement error bound delta_i (normalised)
    blackout_agents: tuple = (1, 2)
    lambdas: tuple = (10.0, 2.0, 50.0, 1.0, 5.0, 0.1)
    beta_th: float = 0.40
    c_info: float = 0.05
    request_gives_evidence: bool = True   # False = "Hold-only" control variant (Reviewer 1 C4)


def _musk_vec(reach: MuskingumReach, K: int):
    return (np.tile(np.array(reach.inflow)[None, :], (K, 1)),
            np.tile(np.array(reach.outflow)[None, :], (K, 1)))


def _musk_step_vec(reach, inflow, outflow, q):
    for j in range(reach.n):
        o = np.maximum(reach.c0 * q + reach.c1 * inflow[:, j] + reach.c2 * outflow[:, j], 0.0)
        inflow[:, j], outflow[:, j] = q, o
        q = o
    return q


class CascadeEnv:
    def __init__(self, basin: BasinCfg, cfg: EnvCfg | None = None):
        self.b, self.cfg = basin, cfg or EnvCfg()
        self.r = (basin.upstream, basin.downstream)
        self.kappa = (basin.kappa(self.r[0]), basin.kappa(self.r[1]))
        self.qmax = (basin.qmax_norm(self.r[0]), basin.qmax_norm(self.r[1]))
        self.dqmax = tuple(self.cfg.dq_frac * q for q in self.qmax)
        self.tau = basin.k_reach1_h
        self.thr = (Thresholds(self.r[0].s_alert, self.r[0].s_crit),
                    Thresholds(basin.q_alert_ratio, basin.q_crit_ratio))

    # ------------------------------------------------------------------ helpers
    def qcap(self, i: int, s):
        r = self.r[i]
        return self.qmax[i] * np.power(np.clip(s / r.s_max, 0.0, None), r.spill_exponent)

    def _natural_flow(self, ev: Event) -> np.ndarray:
        """Unregulated downstream flow (reservoirs pass inflow through) for R_peak."""
        r1, r2 = MuskingumReach(self.b.k_reach1_h, self.b.x_musk), MuskingumReach(self.b.k_reach2_h, self.b.x_musk)
        r1.reset(ev.q_in1[0]); r2.reset(ev.q_in1[0] + ev.q_lat[0])
        out = np.zeros(len(ev.q_in1))
        for t in range(len(out)):
            q2 = r1.step(ev.q_in1[t]) + ev.q_lat[t]
            out[t] = r2.step(q2) + ev.q_loc[t]
        return out

    def _natural_levels(self, ev: Event) -> np.ndarray:
        """Exogenous flood severity used by bulletin issuers (max natural flow in [t, t+H])."""
        nat = self.natural
        H = self.cfg.horizon
        lv = np.zeros(len(nat), int)
        for t in range(len(nat)):
            x = nat[t:t + H + 1].max()
            lv[t] = 2 if x >= self.b.q_crit_ratio else (1 if x >= self.b.q_alert_ratio else 0)
        return lv

    # ------------------------------------------------------------------ episode
    def reset(self, event: Event, seed: int):
        self.rng = np.random.default_rng(seed)
        self.ev = event
        self.t = 0
        self.T = len(event.q_in1)
        self.s = [self.r[0].s_init, self.r[1].s_init]
        q0 = event.q_in1[0]
        self.qout = [q0, q0 + event.q_lat[0]]
        self.reach1 = MuskingumReach(self.b.k_reach1_h, self.b.x_musk); self.reach1.reset(q0)
        self.reach2 = MuskingumReach(self.b.k_reach2_h, self.b.x_musk); self.reach2.reset(self.qout[1])
        self.qin2 = self.qout[0] + event.q_lat[0]
        self.qd = self.qout[1] + event.q_loc[0]
        self.natural = self._natural_flow(event)
        self.forecaster = EnsembleForecaster(event, self.cfg.horizon, 51, issue_every=self.cfg.forecast_every,
                                             rng=np.random.default_rng(seed + 1))
        self.bulletins = BulletinFeed(self.b, event, self._natural_levels(event), self.cfg.bulletin_every,
                                      self.cfg.horizon, rng=np.random.default_rng(seed + 2))
        self.hist = {k: [] for k in ("s1", "s2", "qout1", "qout2", "qd", "qin1", "qin2", "overtop", "dq1", "dq2")}
        self.snapshots = []
        self.requested = [False, False]
        self.last_gauge_t = [-999, -999]
        return self.raw_obs()

    def snapshot(self):
        return {"s": list(self.s), "qout": list(self.qout), "r1": self.reach1.clone(),
                "r2": self.reach2.clone(), "t": self.t}

    # ------------------------------------------------------------------ physics
    def simulate_fixed(self, snap, q_in1, q_lat, q_loc):
        """Route inflows (K, L) from snapshot with releases held fixed (clipped by
        spillway capacity; excess above s_max spills). Returns per-member peaks
        of s1, s2 and Q_d over the window."""
        K, L = q_in1.shape
        s1 = np.full(K, snap["s"][0]); s2 = np.full(K, snap["s"][1])
        r1i, r1o = _musk_vec(snap["r1"], K); r2i, r2o = _musk_vec(snap["r2"], K)
        p1, p2, pd = s1.copy(), s2.copy(), np.zeros(K)
        for j in range(L):
            o1 = np.minimum(snap["qout"][0], self.qcap(0, s1))
            s1 = s1 + self.kappa[0] * (q_in1[:, j] - o1)
            spill = np.maximum(s1 - self.r[0].s_max, 0) / self.kappa[0]
            s1 = np.minimum(s1, self.r[0].s_max); o1 = o1 + spill
            qin2 = _musk_step_vec(snap["r1"], r1i, r1o, o1) + q_lat[:, j]
            o2 = np.minimum(snap["qout"][1], self.qcap(1, s2))
            s2 = s2 + self.kappa[1] * (qin2 - o2)
            spill = np.maximum(s2 - self.r[1].s_max, 0) / self.kappa[1]
            s2 = np.minimum(s2, self.r[1].s_max); o2 = o2 + spill
            qd = _musk_step_vec(snap["r2"], r2i, r2o, o2) + q_loc[:, j]
            p1, p2, pd = np.maximum(p1, s1), np.maximum(p2, s2), np.maximum(pd, qd)
        return p1, p2, pd

    def forecast_peaks(self, t_issue: int):
        """Peaks per ensemble member under the CURRENT release (Eq. 10)."""
        ens = self.forecaster.ensemble(t_issue)
        off = self.t - t_issue
        sl = slice(off, off + self.cfg.horizon)
        return self.simulate_fixed(self.snapshot(), ens["q_in1"][:, sl], ens["q_lat"][:, sl], ens["q_loc"][:, sl])

    def reference_state(self, t: int, mode: str = "counterfactual"):
        """Outcome used to score reliabilities of evidence built at time t
        (available once t + H <= current time)."""
        H = self.cfg.horizon
        if mode == "realised":
            s1 = max(self.hist["s1"][t:t + H + 1]); qd = max(self.hist["qd"][t:t + H + 1])
        else:   # action-independent: realised exogenous inflows, release held at its time-t value
            sl = slice(t, t + H)
            p1, _, pd = self.simulate_fixed(self.snapshots[t], self.ev.q_in1[None, sl],
                                            self.ev.q_lat[None, sl], self.ev.q_loc[None, sl])
            s1, qd = float(p1[0]), float(pd[0])
        return self.thr[0].state(s1), self.thr[1].state(qd)

    # ------------------------------------------------------------------ observation
    def gauge(self, i: int):
        """Gauge reading of agent i's indicator, or None (not scheduled / blackout)."""
        sc = self.ev.scenario
        if sc.type == "gauge_blackout" and (i + 1) in self.cfg.blackout_agents:
            start = self.ev.peak_hour - int(sc.params.get("hours_before_peak", 40))
            if start <= self.t < start + int(sc.params.get("duration", 40)):
                return None
        due = (self.t - self.last_gauge_t[i] >= self.cfg.gauge_every) or self.requested[i]
        if not due:
            return "stale"
        self.last_gauge_t[i] = self.t
        x = self.s[0] if i == 0 else self.qd
        return float(x + self.rng.uniform(-self.cfg.gauge_delta, self.cfg.gauge_delta))

    def raw_obs(self):
        t, ev = self.t, self.ev
        t_iss = self.forecaster.issue_time(t)
        ens = self.forecaster.ensemble(t_iss)            # latest issued forecast only (no leakage)
        off = t - t_iss
        sl = slice(off + 1, off + 1 + self.cfg.horizon)
        f_mean = (float(ens["q_in1"][:, sl].mean()), float(ens["q_lat"][:, sl].mean()))
        f_max = (float(ens["q_in1"][:, sl].mean(0).max()), float(ens["q_lat"][:, sl].mean(0).max()))
        out = []
        for i in range(2):
            qin = ev.q_in1[t] if i == 0 else self.qin2
            hyd = [self.s[i], qin, self.qout[i], f_mean[i], f_max[i]]   # Eqs. 4-5 (forecast summarised)
            if i == 1:
                lag = int(round(self.tau))
                q1lag = self.hist["qout1"][t - lag] if t - lag >= 0 and self.hist["qout1"] else self.qout[0]
                hyd += [q1lag, self.qd]
            out.append({"t": t, "agent": i, "hyd": np.array(hyd, float), "gauge": self.gauge(i),
                        "requested": self.requested[i]})
        self.requested = [False, False]
        return out

    # ------------------------------------------------------------------ step
    def step(self, actions, risk=(0.0, 0.0), bel2=0.0):
        """actions: [(dq_norm in [-1,1], iota in {0,1}), ...] for agents 1, 2.
        risk: pessimism-weighted risk index R_i of each agent (Eq. 24).
        Returns rewards (without R_info, added by the runner) and done."""
        lam = self.cfg.lambdas
        ev, t = self.ev, self.t
        self.snapshots.append(self.snapshot())
        dq_exec = []
        for i, (a, iota) in enumerate(actions):
            dq = float(np.clip(a, -1, 1)) * self.dqmax[i] * (1 - int(iota))
            q = float(np.clip(self.qout[i] + dq, 0.0, self.qcap(i, self.s[i])))
            dq_exec.append(q - self.qout[i])
            self.qout[i] = q
            self.requested[i] = bool(iota) and self.cfg.request_gives_evidence
        sc = ev.scenario
        if sc.type == "uncoordinated_release":            # Scenario E: 6 h at Q_max upstream
            st = ev.peak_hour - int(sc.params.get("start_before_peak", 24))
            if st <= t < st + int(sc.params.get("hours", 6)):
                self.qout[0] = float(self.qcap(0, self.s[0]))
        # reservoir 1
        self.s[0] += self.kappa[0] * (ev.q_in1[t] - self.qout[0])
        over1 = self.s[0] > self.r[0].s_max
        if over1:
            self.qout[0] += (self.s[0] - self.r[0].s_max) / self.kappa[0]; self.s[0] = self.r[0].s_max
        if self.s[0] < self.r[0].s_min:
            self.qout[0] = max(0.0, self.qout[0] - (self.r[0].s_min - self.s[0]) / self.kappa[0]); self.s[0] = self.r[0].s_min
        # routing + reservoir 2
        self.qin2 = self.reach1.step(self.qout[0]) + ev.q_lat[t]
        self.s[1] += self.kappa[1] * (self.qin2 - self.qout[1])
        over2 = self.s[1] > self.r[1].s_max
        if over2:
            self.qout[1] += (self.s[1] - self.r[1].s_max) / self.kappa[1]; self.s[1] = self.r[1].s_max
        if self.s[1] < self.r[1].s_min:
            self.qout[1] = max(0.0, self.qout[1] - (self.r[1].s_min - self.s[1]) / self.kappa[1]); self.s[1] = self.r[1].s_min
        self.qd = self.reach2.step(self.qout[1]) + ev.q_loc[t]
        for k, v in (("s1", self.s[0]), ("s2", self.s[1]), ("qout1", self.qout[0]), ("qout2", self.qout[1]),
                     ("qd", self.qd), ("qin1", ev.q_in1[t]), ("qin2", self.qin2), ("overtop", over1 or over2),
                     ("dq1", dq_exec[0]), ("dq2", dq_exec[1])):
            self.hist[k].append(v)
        # ---------------- rewards (Eqs. 32-37, R_info added by the runner)
        r_flood = -lam[0] * max(0.0, self.qd - 1.0)
        absorb = self.qout[1] + (self.r[1].s_max - self.s[1]) / self.kappa[1]
        r_coord = -lam[4] * float(bel2 >= self.cfg.beta_th) * max(0.0, self.qout[0] - absorb)
        rewards = []
        for i in range(2):
            r = self.r[i]
            phi = max(0.0, (self.s[i] - r.s_warn) / (r.s_max - r.s_warn))
            r_safety = -lam[1] * risk[i] * phi - lam[2] * float(over1 if i == 0 else over2)
            r_smooth = -lam[5] * abs(dq_exec[i]) / self.dqmax[i]
            rewards.append(r_flood + r_safety + r_coord + r_smooth)
        self.t += 1
        done = self.t >= min(self.T, EPISODE_HOURS) - 1
        return self.raw_obs(), rewards, done

    # ------------------------------------------------------------------ metrics
    def episode_metrics(self):
        qd = np.array(self.hist["qd"])
        nat = self.natural[:len(qd)]
        overtop = bool(np.any(self.hist["overtop"]))
        exceed = bool(np.any(qd > 1.0))
        return {"success": (not exceed) and (not overtop),
                "overtop": overtop, "downstream_exceed": exceed,
                "E_peak": float(max(0.0, qd.max() - 1.0)),
                "T_unsafe": float(np.sum(qd > 1.0)),
                "R_peak": float((1 - qd.max() / max(nat.max(), 1e-9)) * 100),
                "C_ctrl": float(np.sum(np.abs(self.hist["dq1"])) + np.sum(np.abs(self.hist["dq2"])))}
