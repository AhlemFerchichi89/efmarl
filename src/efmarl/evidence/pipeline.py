"""Evidence pipelines ("observers"): turn the raw observations of the
environment into each method's agent observations and decision quantities.

  ours        full evidential pipeline (Sections 3.3-3.7, revised)
  bf          Bayesian fusion of pignistic probabilities, fixed reliabilities
  ddef        Dirichlet (subjective-logic) masses + Dempster within/between agents
  fzf         fuzzy fusion (Gaussian memberships + Takagi-Sugeno rules), cf. Yao et al. 2025
  llm_ne      LLM output passed as fully trusted guidance (no fusion)
  marlin      LLM interpretation added to observations (MARLIN-Obs)
  marlin_orig LLM selects a scenario template (normal / flood / emergency) that sets
              coordination and reward-shaping weights (original MARLIN mechanism)
  maddpg      numerical observations only
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import mass as M
from .fusion import FusionConfig, inter_agent, intra_agent
from .reliability import ReliabilityLearner
from .sources import Thresholds, age_discount_factor, forecast_mass, gauge_mass, text_mass

RULES_TEXT = ("Keep storage below the warning level when a flood is expected (pre-release); "
              "never release more than the downstream channel can carry unless the dam is at risk.")


@dataclass
class EvidenceSettings:
    n0: float = 3
    r_gauge: float = 0.9
    gauge_upward: bool = True
    gauge_tau_h: float = 6.0          # ignorance growth of a stale gauge reading
    text_tau_h: float = 12.0
    horizon: int = 48
    n_samples: int = 5
    n_samples_request: int = 10
    prompt_numeric: bool = False
    rho: float = 0.7
    beta_hard: float = 0.7
    beta_pl: float = 0.9
    n_max_requests: int = 3
    physical_masks: bool = True
    rising_rate: float = 0.05
    mapping: str = "static"
    zeta: dict | None = None
    use_self_consistency: bool = True


class BaseObserver:
    name = "base"
    uses_text = True
    obs_extra = 0                      # number of evidential features appended to hyd

    def __init__(self, env, interpreter, st: EvidenceSettings, fusion: FusionConfig | None = None,
                 rel_cfg: dict | None = None):
        self.env, self.llm, self.st = env, interpreter, st
        self.fcfg = fusion or FusionConfig()
        self.rel_cfg = rel_cfg or {}
        self.zeta = st.zeta or {"certain": 0.9, "likely": 0.75, "possible": 0.5, "unclear": 0.25}

    # ----------------------------------------------------------------- episode
    def reset(self):
        self.last_gauge = [None, None]           # (value, t)
        self.last_text = [None, None]            # (mass, hour, parsed samples)
        self.last_query_t = [-1, -1]
        self.consec = [0, 0]
        self.bel2_prev = 0.0
        self.log = []

    # ----------------------------------------------------------------- sources
    def _gauge_mass(self, i, raw, t):
        g = raw["gauge"]
        thr = self.env.thr[i]
        if g is None:                                       # blackout
            self.last_gauge[i] = None
            return M.vacuous()
        if g == "stale":
            if self.last_gauge[i] is None:
                return M.vacuous()
            v, t0 = self.last_gauge[i]
            m = gauge_mass(v, self.env.cfg.gauge_delta, thr, self.st.r_gauge, self.st.gauge_upward)
            return M.discount(m, float(np.exp(-(t - t0) / self.st.gauge_tau_h)))
        self.last_gauge[i] = (g, t)
        return gauge_mass(g, self.env.cfg.gauge_delta, thr, self.st.r_gauge, self.st.gauge_upward)

    def _forecast(self, t, requested_any):
        t_issue = t if requested_any else self.env.forecaster.issue_time(t)
        p1, _, pd = self.env.forecast_peaks(t_issue)
        return (p1, pd)

    def _text(self, i, raw, t):
        """Query the LLM only when a new bulletin was issued or on request."""
        env = self.env
        new = env.bulletins.since(self.last_query_t[i], t)
        req = raw["requested"]
        if (new or req) and self.uses_text:
            # latest bulletin only (issue time <= t): keeps prompts cacheable, no leakage
            reports = (new or [b for b in env.bulletins.items if b.hour <= t])[-1:]
            loc = (env.b.upstream.name + " reservoir") if i == 0 else env.b.extra.get("station", "control point")
            numeric = None
            if self.st.prompt_numeric:
                h = raw["hyd"]
                numeric = {"s": h[0], "qin": h[1], "qout": h[2], "trend": "rising" if h[4] > h[1] else "falling"}
            system, user = _prompt(loc, env.b.upstream.name if i == 0 else env.b.downstream.name,
                                   reports, self.st.horizon, numeric)
            n = self.st.n_samples_request if req else self.st.n_samples
            parsed, _ = self.llm.sample(system, user, n)
            m, diag = text_mass(parsed, self.zeta, self.st.use_self_consistency)
            dq = float(np.mean([p["release_adjustment"] for p in parsed])) if parsed else 0.0
            hour = reports[-1].hour if reports else t
            self.last_text[i] = (m, hour, parsed, dq, diag)
            self.last_query_t[i] = t
        if self.last_text[i] is None:
            return M.vacuous(), [], 0.0
        m, hour, parsed, dq, _ = self.last_text[i]
        return M.discount(m, age_discount_factor(t - hour, self.st.text_tau_h)), parsed, dq

    # ----------------------------------------------------------------- masks
    def allow_request(self, i, raw, info):
        if info.get("bel", 0) >= self.st.beta_hard or self.consec[i] >= self.st.n_max_requests:
            return False
        if self.st.physical_masks:
            r = self.env.r[i]
            if info.get("pl", 0) >= self.st.beta_pl or raw["hyd"][0] >= r.s_warn:
                return False
            if raw["hyd"][4] - raw["hyd"][1] > self.st.rising_rate * self.st.horizon / 4:
                return False
        return True

    def note_action(self, i, iota):
        self.consec[i] = self.consec[i] + 1 if iota else 0

    def outcome_update(self, t_now):
        pass

    def obs_dim(self, i):
        return 5 + (2 if i == 1 else 0) + self.obs_extra + (1 if i == 0 else 0)


def _prompt(loc, dam, reports, H, numeric):
    from ..llm.interpreter import build_prompt
    return build_prompt(loc, dam, RULES_TEXT, reports, H, numeric)


def _p_crit_from_peaks(peaks, thr: Thresholds):
    return float(np.mean([thr.state(x) == M.CRIT for x in peaks]))


# ============================================================================ ours
class EvidentialObserver(BaseObserver):
    name = "ours"
    obs_extra = 6                       # Bel, Pl, u, K_T, dQ_LLM, c

    def reset(self):
        super().reset()
        rc = self.rel_cfg
        self.rel = [ReliabilityLearner(alpha_init=rc.get("alpha_init", .95), alpha_min=rc.get("alpha_min", .05),
                                       alpha_max=rc.get("alpha_max", .95), lr=rc.get("lr", .05),
                                       horizon=self.st.horizon, fixed=rc.get("fixed", False)) for _ in range(2)]
        self.ref_mode = rc.get("reference", "counterfactual")

    def process(self, raws, t):
        env = self.env
        p1, pd = self._forecast(t, any(r["requested"] for r in raws))
        peaks = (p1, pd)
        evid, out, infos = [], [], []
        for i, raw in enumerate(raws):
            mF = forecast_mass(peaks[i], env.thr[i], self.st.n0)
            mG = self._gauge_mass(i, raw, t)
            mT, parsed, dq = self._text(i, raw, t)
            rawm = {"F": mF, "G": mG, "T": mT}
            self.rel[i].record(t, rawm)
            e = intra_agent(rawm, self.rel[i].alpha, self.fcfg)
            evid.append((e, dq))
        gamma = M.STATIC_GAMMA
        if self.st.mapping == "state_dependent":
            r2 = env.r[1]
            headroom = (r2.s_max - env.s[1]) / env.kappa[1]          # in Q_safe-hours
            surplus = max(0.0, float(np.mean(p1)) - env.r[0].s_crit) / env.kappa[0]
            gamma = M.state_dependent_gamma(headroom, surplus, lateral_high=raws[1]["hyd"][4] > 0.5)
        m2 = inter_agent(evid[0][0].m_loc, evid[1][0].m_loc, env.tau, gamma, self.fcfg)
        fused = [evid[0][0].m_loc, m2]
        for i, raw in enumerate(raws):
            e, dq = evid[i]
            dqv = M.decision_quantities(fused[i], self.st.rho)
            c = self.rel[i].alpha["T"] * (1 - e.k_text) if self.fcfg.use_text else 0.0
            if not getattr(self, "credibility", True):       # ablation: c_i = 1
                c = 1.0 if self.fcfg.use_text else 0.0
            info = {**dqv, "k_text": e.k_text, "c": c, "dq_llm": dq, "m": fused[i],
                    "alpha": dict(self.rel[i].alpha)}
            feats = [dqv["bel"], dqv["pl"], dqv["u"], e.k_text, dq, c]
            if i == 0:
                feats.append(self.bel2_prev)
            out.append(np.concatenate([raw["hyd"], feats]).astype(np.float32))
            info["allow_request"] = self.allow_request(i, raw, info)
            infos.append(info)
        self.bel2_prev = infos[1]["bel"]
        self.outcome_update(t)
        return out, infos

    def outcome_update(self, t_now):
        for i in range(2):
            for t0, masses in self.rel[i].ready(t_now):
                ref = self.env.reference_state(t0, self.ref_mode)[i]
                self.rel[i].update(masses, ref)


# ============================================================================ BF
class BayesianObserver(BaseObserver):
    name = "bf"
    obs_extra = 4                        # P(Safe), P(Alert), P(Crit), dQ_LLM

    def process(self, raws, t):
        p1, pd = self._forecast(t, any(r["requested"] for r in raws))
        out, infos = [], []
        for i, raw in enumerate(raws):
            ps = []
            for m, a in ((forecast_mass((p1, pd)[i], self.env.thr[i], self.st.n0), 0.95),
                         (self._gauge_mass(i, raw, t), 0.95)):
                ps.append(a * M.pignistic(m) + (1 - a) / 3)
            mT, _, dq = self._text(i, raw, t)
            ps.append(0.95 * M.pignistic(mT) + 0.05 / 3)
            p = np.prod(ps, axis=0)
            p = p / p.sum()
            mb = np.zeros(M.N_SUB); mb[[M.SAFE, M.ALERT, M.CRIT]] = p
            info = {"bel": p[2], "pl": p[2], "u": 0.0, "risk": p[2], "c": 1.0, "dq_llm": dq, "m": mb}
            feats = [*p, dq] + ([self.bel2_prev] if i == 0 else [])
            out.append(np.concatenate([raw["hyd"], feats]).astype(np.float32))
            info["allow_request"] = self.allow_request(i, raw, info)
            infos.append(info)
        self.bel2_prev = infos[1]["bel"]
        return out, infos


# ============================================================================ DDEF
def _dirichlet_mass(evidence: np.ndarray) -> np.ndarray:
    """Subjective-logic opinion: b_k = e_k / S, u = K / S (Sensoy et al., 2018)."""
    S = evidence.sum() + 3.0
    m = np.zeros(M.N_SUB)
    for k, a in enumerate((M.SAFE, M.ALERT, M.CRIT)):
        m[a] = evidence[k] / S
    m[M.THETA] = 3.0 / S
    return m


class DDEFObserver(BaseObserver):
    name = "ddef"
    obs_extra = 5                        # Bel, Pl, u, dQ_LLM, P(crit)

    def process(self, raws, t):
        p1, pd = self._forecast(t, any(r["requested"] for r in raws))
        locs, dqs = [], []
        for i, raw in enumerate(raws):
            thr = self.env.thr[i]
            counts = np.zeros(3)
            for x in (p1, pd)[i]:
                counts[[M.SAFE, M.ALERT, M.CRIT].index(thr.state(x))] += 1
            mF = _dirichlet_mass(counts)
            mG = _dirichlet_mass(10 * M.pignistic(self._gauge_mass(i, raw, t)) *
                                 (0 if raw["gauge"] is None else 1))
            mT, _, dq = self._text(i, raw, t)
            mT = _dirichlet_mass(10 * M.pignistic(mT) * (1 - mT[M.THETA]))
            locs.append(M.dempster(M.dempster(mF, mG), mT))
            dqs.append(dq)
        msg = M.push_forward(locs[0], M.STATIC_GAMMA)
        fused = [locs[0], M.dempster(locs[1], msg)]
        out, infos = [], []
        for i, raw in enumerate(raws):
            q = M.decision_quantities(fused[i], self.st.rho)
            info = {**q, "c": 1.0, "dq_llm": dqs[i], "m": fused[i]}
            feats = [q["bel"], q["pl"], q["u"], dqs[i], M.pignistic(fused[i])[2]] + ([self.bel2_prev] if i == 0 else [])
            out.append(np.concatenate([raw["hyd"], feats]).astype(np.float32))
            info["allow_request"] = self.allow_request(i, raw, info)
            infos.append(info)
        self.bel2_prev = infos[1]["bel"]
        return out, infos


# ============================================================================ FZF
def _g(x, c, s):
    return float(np.exp(-(x - c) ** 2 / (2 * s ** 2)))


class FuzzyObserver(BaseObserver):
    """Fuzzy fusion baseline (Reviewer 1 C5), adapted from LLM-guided multiagent
    fuzzy RL (Yao et al., IEEE TFUZZ 2025): Gaussian memberships (low / medium / high)
    on forecast exceedance probability, gauge indicator and LLM critical score,
    combined by a zero-order Takagi-Sugeno rule base into a fuzzy risk in [0, 1]."""
    name = "fzf"
    obs_extra = 3

    def _risk(self, pf, g, pt):
        mf = [_g(pf, c, 0.2) for c in (0.0, 0.5, 1.0)]
        mg = [_g(g, c, 0.2) for c in (0.0, 0.5, 1.0)]
        mt = [_g(pt, c, 0.2) for c in (0.0, 0.5, 1.0)]
        rules, num, den = [], 0.0, 0.0
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    w = mf[a] * mg[b] * mt[c]
                    y = (0.5 * a + 0.3 * b + 0.2 * c) / 2.0       # consequent: weighted severity
                    num += w * y
                    den += w
        return num / max(den, 1e-12)

    def process(self, raws, t):
        p1, pd = self._forecast(t, any(r["requested"] for r in raws))
        out, infos = [], []
        for i, raw in enumerate(raws):
            thr = self.env.thr[i]
            pf = _p_crit_from_peaks((p1, pd)[i], thr)
            g = raw["gauge"] if isinstance(raw["gauge"], float) else (self.last_gauge[i][0] if self.last_gauge[i] else thr.alert)
            if isinstance(raw["gauge"], float):
                self.last_gauge[i] = (raw["gauge"], t)
            gn = float(np.clip((g - thr.alert * 0.5) / (thr.critical - thr.alert * 0.5), 0, 1))
            mT, _, dq = self._text(i, raw, t)
            pt = float(M.pignistic(mT)[2])
            r = self._risk(pf, gn, pt)
            info = {"bel": r, "pl": r, "u": 0.0, "risk": r, "c": 1.0, "dq_llm": dq}
            feats = [r, pf, dq] + ([self.bel2_prev] if i == 0 else [])
            out.append(np.concatenate([raw["hyd"], feats]).astype(np.float32))
            info["allow_request"] = self.allow_request(i, raw, info)
            infos.append(info)
        self.bel2_prev = infos[1]["bel"]
        return out, infos


# ============================================================================ LLM-only / MARLIN / numeric
class LLMObserver(BaseObserver):
    """llm_ne (trusted guidance, c = 1) and marlin (interpretation in observation)."""
    obs_extra = 4

    def __init__(self, *a, mode="llm_ne", **k):
        super().__init__(*a, **k)
        self.name = mode

    def process(self, raws, t):
        p1, pd = self._forecast(t, any(r["requested"] for r in raws))
        out, infos = [], []
        for i, raw in enumerate(raws):
            mT, parsed, dq = self._text(i, raw, t)
            p = M.pignistic(mT)
            pf = _p_crit_from_peaks((p1, pd)[i], self.env.thr[i])
            risk = p[2] if self.name == "llm_ne" else pf
            info = {"bel": risk, "pl": risk, "u": 0.0, "risk": risk,
                    "c": 1.0 if self.name == "llm_ne" else 0.0, "dq_llm": dq, "template": _template(p)}
            feats = [*p, dq] + ([self.bel2_prev] if i == 0 else [])
            out.append(np.concatenate([raw["hyd"], feats]).astype(np.float32))
            info["allow_request"] = self.allow_request(i, raw, info)
            infos.append(info)
        self.bel2_prev = infos[1]["bel"]
        return out, infos


def _template(p):
    """MARLIN-style scenario template selected from the LLM interpretation."""
    return "emergency" if p[2] >= 0.5 else ("flood" if p[1] + p[2] >= 0.5 else "normal")


MARLIN_TEMPLATES = {          # multipliers of (lambda_2 safety, lambda_5 coordination)
    "normal": (0.5, 0.5), "flood": (1.0, 1.0), "emergency": (2.0, 2.0)}


class NumericObserver(BaseObserver):
    name = "maddpg"
    uses_text = False
    obs_extra = 1

    def process(self, raws, t):
        p1, pd = self._forecast(t, any(r["requested"] for r in raws))
        out, infos = [], []
        for i, raw in enumerate(raws):
            pf = _p_crit_from_peaks((p1, pd)[i], self.env.thr[i])
            info = {"bel": pf, "pl": pf, "u": 0.0, "risk": pf, "c": 0.0, "dq_llm": 0.0}
            feats = [pf] + ([self.bel2_prev] if i == 0 else [])
            out.append(np.concatenate([raw["hyd"], feats]).astype(np.float32))
            info["allow_request"] = self.allow_request(i, raw, info)
            infos.append(info)
        self.bel2_prev = infos[1]["bel"]
        return out, infos


def make_observer(method, env, interpreter, st, fusion=None, rel_cfg=None):
    if method == "ours":
        return EvidentialObserver(env, interpreter, st, fusion, rel_cfg)
    if method == "bf":
        return BayesianObserver(env, interpreter, st)
    if method == "ddef":
        return DDEFObserver(env, interpreter, st)
    if method == "fzf":
        return FuzzyObserver(env, interpreter, st)
    if method in ("llm_ne", "marlin", "marlin_orig"):
        return LLMObserver(env, interpreter, st, mode=method)
    if method in ("maddpg", "rco", "mpc"):
        return NumericObserver(env, interpreter, st)
    raise ValueError(method)
