"""Non-learned baselines (Section 4.3): rule-curve operation (RCO) and
centralised model predictive control (MPC)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from ..env.basin import MuskingumReach


class RuleCurve:
    """Storage-band rule curve without forecasts or text (Wan et al., 2023 style).

    band          target release
    s < s_cons    0.8 * inflow        (refill to conservation level)
    s_cons..warn  inflow              (pass-through)
    warn..crit    max(inflow, 1.0 share of Q_safe)
    >= crit       spillway capacity
    """

    def __init__(self, env, s_cons=0.55, share=(0.5, 1.0)):
        self.env, self.s_cons, self.share = env, s_cons, share

    def reset(self):
        pass

    def act(self, t):
        env = self.env
        acts = []
        for i in range(2):
            s, r = env.s[i], env.r[i]
            qin = env.ev.q_in1[t] if i == 0 else env.qin2
            if s < self.s_cons:
                target = 0.8 * qin
            elif s < r.s_warn:
                target = qin
            elif s < r.s_crit:
                target = max(qin, self.share[i])
            else:
                target = float(env.qcap(i, s))
            a = (target - env.qout[i]) / env.dqmax[i]
            acts.append((float(np.clip(a, -1, 1)), 0))
        return acts


class MPC:
    """Centralised receding-horizon optimisation (48 h horizon, re-planned every
    6 h) using ensemble-mean forecasts and TRUE storage states (informed
    reference). The cascade is linear in the releases, so the plan is the
    solution of a linear program (HiGHS)."""

    def __init__(self, env, horizon=48, replan=6, lambdas=(10, 2, 50, 1, 5, 0.1)):
        self.env, self.H, self.replan, self.lam = env, horizon, replan, lambdas
        self.plan, self.plan_t = None, -999

    def reset(self):
        self.plan, self.plan_t = None, -999

    def _impulse(self, reach: MuskingumReach, L):
        R = np.zeros((L, L))
        for k in range(L):
            r = reach.clone()
            for a in range(len(r.inflow)):
                r.inflow[a] = r.outflow[a] = 0.0
            for j in range(L):
                R[j, k] = r.step(1.0 if j == k else 0.0)
        return R

    def _free(self, reach, L, u_hold):
        r = reach.clone()
        return np.array([r.step(0.0) for _ in range(L)])

    def _solve(self, t):
        env, L, lam = self.env, self.H, self.lam
        t_iss = env.forecaster.issue_time(t)
        ens = env.forecaster.ensemble(t_iss)
        off = t - t_iss
        f = {k: np.pad(v.mean(0)[off:off + L], (0, max(0, L - len(v.mean(0)[off:off + L]))), mode="edge")
             for k, v in ens.items()}
        R1, R2 = self._impulse(env.reach1, L), self._impulse(env.reach2, L)
        z1, z2 = self._free(env.reach1, L, 0), self._free(env.reach2, L, 0)
        k1, k2 = env.kappa
        C = np.tril(np.ones((L, L)))
        # variables: u1(L), u2(L), e(L) exceed, o1(L), o2(L), w1(L), w2(L) warn, d1(L), d2(L) |du|
        n = 9 * L
        idx = {name: slice(j * L, (j + 1) * L) for j, name in enumerate(["u1", "u2", "e", "o1", "o2", "w1", "w2", "d1", "d2"])}
        c = np.zeros(n)
        c[idx["e"]] = lam[0]; c[idx["o1"]] = lam[2]; c[idx["o2"]] = lam[2]
        c[idx["w1"]] = lam[1]; c[idx["w2"]] = lam[1]
        c[idx["d1"]] = lam[5] / env.dqmax[0]; c[idx["d2"]] = lam[5] / env.dqmax[1]
        A, b = [], []

        def row():
            return np.zeros(n)
        r1, r2 = env.r
        s10 = env.s[0] + k1 * C @ f["q_in1"]            # storage with zero release
        # qin2 = R1 u1 + z1 + q_lat ; s2 = s20 + k2 C (qin2 - u2)
        s20 = env.s[1] + k2 * C @ (z1 + f["q_lat"])
        qd0 = z2 + f["q_loc"]
        for j in range(L):
            # s1_j = s10_j - k1 C_j u1 ;  s1 - o1 <= s_max ; s1 - w1 <= s_warn ; s1 >= s_min
            a = row(); a[idx["u1"]] = -k1 * C[j]; a[idx["o1"].start + j] = -1
            A.append(a); b.append(r1.s_max - s10[j])
            a = row(); a[idx["u1"]] = -k1 * C[j]; a[idx["w1"].start + j] = -1
            A.append(a); b.append(r1.s_warn - s10[j])
            a = row(); a[idx["u1"]] = k1 * C[j]
            A.append(a); b.append(s10[j] - r1.s_min)
            # s2_j = s20_j + k2 C_j (R1 u1 - u2)
            g = k2 * (C[j] @ R1)
            a = row(); a[idx["u1"]] = g; a[idx["u2"]] = -k2 * C[j]; a[idx["o2"].start + j] = -1
            A.append(a); b.append(r2.s_max - s20[j])
            a = row(); a[idx["u1"]] = g; a[idx["u2"]] = -k2 * C[j]; a[idx["w2"].start + j] = -1
            A.append(a); b.append(r2.s_warn - s20[j])
            a = row(); a[idx["u1"]] = -g; a[idx["u2"]] = k2 * C[j]
            A.append(a); b.append(s20[j] - r2.s_min)
            # qd_j = qd0_j + R2_j u2 ; qd - e <= 1
            a = row(); a[idx["u2"]] = R2[j]; a[idx["e"].start + j] = -1
            A.append(a); b.append(1.0 - qd0[j])
            # ramping |u_j - u_{j-1}| <= d_j <= dqmax
            for ui, di, q0 in (("u1", "d1", env.qout[0]), ("u2", "d2", env.qout[1])):
                for sgn in (1, -1):
                    a = row(); a[idx[ui].start + j] = sgn; a[idx[di].start + j] = -1
                    if j > 0:
                        a[idx[ui].start + j - 1] = -sgn
                        A.append(a); b.append(0.0)
                    else:
                        A.append(a); b.append(sgn * q0)
        bounds = ([(0, env.qmax[0])] * L + [(0, env.qmax[1])] * L + [(0, None)] * (5 * L)
                  + [(0, env.dqmax[0])] * L + [(0, env.dqmax[1])] * L)
        res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
        if res.status != 0:
            return None
        return res.x[idx["u1"]], res.x[idx["u2"]]

    def act(self, t):
        env = self.env
        if self.plan is None or t - self.plan_t >= self.replan:
            sol = self._solve(t)
            if sol is not None:
                self.plan, self.plan_t = sol, t
        acts = []
        for i in range(2):
            if self.plan is None:
                acts.append((0.0, 0)); continue
            target = self.plan[i][min(t - self.plan_t, self.H - 1)]
            acts.append((float(np.clip((target - env.qout[i]) / env.dqmax[i], -1, 1)), 0))
        return acts
