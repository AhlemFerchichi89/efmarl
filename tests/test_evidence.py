import numpy as np
import pytest

from efmarl.evidence import mass as M
from efmarl.evidence.sources import Thresholds, forecast_mass, gauge_mass, text_mass
from efmarl.evidence.reliability import ReliabilityLearner

rng = np.random.default_rng(0)


def rand_mass(nondogmatic=True):
    m = rng.random(M.N_SUB)
    m[0] = 0
    if nondogmatic:
        m[M.THETA] += 0.1
    return m / m.sum()


def test_sums_to_one():
    for rule in ["pcr5", "dempster", "yager", "murphy", "cautious"]:
        for _ in range(50):
            out = M.combine(rule, rand_mass(), rand_mass())
            assert out[0] == pytest.approx(0, abs=1e-9)
            assert out.sum() == pytest.approx(1, abs=1e-9)
            assert (out >= -1e-12).all()


def test_cautious_idempotent():
    for _ in range(50):
        m = rand_mass()
        assert np.allclose(M.cautious(m, m), m, atol=1e-8)


def test_weights_roundtrip():
    for _ in range(50):
        m = rand_mass()
        assert np.allclose(M.mass_from_weights(M.conjunctive_weights(m)), m, atol=1e-8)


def test_vacuous_is_neutral():
    m = rand_mass()
    for rule in ["pcr5", "dempster", "yager"]:
        assert np.allclose(M.combine(rule, m, M.vacuous()), m, atol=1e-9)
    # cautious rule: vacuous is neutral only for separable masses (all w <= 1)
    sep = M.dempster(M.from_dict({M.CRIT: 0.6, M.THETA: 0.4}),
                     M.from_dict({M.ALERT | M.CRIT: 0.5, M.THETA: 0.5}))
    assert (M.conjunctive_weights(sep)[1:7] <= 1 + 1e-9).all()
    assert np.allclose(M.cautious(sep, M.vacuous()), sep, atol=1e-9)


def test_pcr5_known_example():
    # Smarandache & Dezert: m1(A)=0.6,m1(B)=0.4 ; m2(A)=0.2 m2(B)=0.8 (A,B disjoint)
    m1 = M.from_dict({M.SAFE: 0.6, M.CRIT: 0.4})
    m2 = M.from_dict({M.SAFE: 0.2, M.CRIT: 0.8})
    out = M.pcr5(m1, m2)
    a = 0.12 + 0.6**2 * 0.8 / 1.4 + 0.2**2 * 0.4 / 0.6
    assert out[M.SAFE] == pytest.approx(a)
    assert out.sum() == pytest.approx(1)


def test_discount_nondogmatic():
    m = M.from_dict({M.CRIT: 1.0})
    d = M.discount(m, 0.9)
    assert d[M.THETA] == pytest.approx(0.1)


def test_belief_plausibility():
    m = M.from_dict({M.CRIT: 0.3, M.ALERT | M.CRIT: 0.2, M.THETA: 0.5})
    assert M.bel(m, M.CRIT) == pytest.approx(0.3)
    assert M.pl(m, M.CRIT) == pytest.approx(1.0)


def test_upward_closure():
    assert M.upward_closure(M.ALERT) == M.ALERT | M.CRIT
    assert M.upward_closure(M.SAFE | M.ALERT) == M.THETA
    assert M.upward_closure(M.CRIT) == M.CRIT


def test_mapping():
    m = M.from_dict({M.SAFE: 0.5, M.CRIT: 0.5})
    out = M.push_forward(m, M.STATIC_GAMMA)
    assert out[M.SAFE | M.ALERT] == pytest.approx(0.5)
    assert out[M.CRIT] == pytest.approx(0.5)


def test_sources():
    thr = Thresholds(alert=1.0, critical=2.0)
    mf = forecast_mass(np.array([0.5] * 10 + [2.5] * 41), thr, n0=3)
    assert mf[M.THETA] == pytest.approx(3 / 54)
    mg = gauge_mass(None, 0.1, thr, 0.9)
    assert mg[M.THETA] == 1.0
    mg = gauge_mass(1.5, 0.05, thr, 0.9, upward=True)
    assert mg[M.ALERT | M.CRIT] == pytest.approx(0.9)
    zeta = {"certain": 0.9, "likely": 0.75, "possible": 0.5, "unclear": 0.25}
    s = {"support": {"Critical": 0.8, "Alert": 0.2}, "hedge": "likely"}
    mt, info = text_mass([s] * 5, zeta)
    assert info["delta_sc"] == pytest.approx(0)
    assert mt.sum() == pytest.approx(1)
    mt, info = text_mass([], zeta)
    assert mt[M.THETA] == 1.0


def test_reliability_drops_for_wrong_source():
    rl = ReliabilityLearner(lr=0.2)
    wrong = M.from_dict({M.SAFE: 0.9, M.THETA: 0.1})
    right = M.from_dict({M.CRIT: 0.9, M.THETA: 0.1})
    for _ in range(30):
        rl.update({"T": wrong, "F": right}, M.CRIT)
    assert rl.alpha["T"] < 0.3 and rl.alpha["F"] > 0.9
