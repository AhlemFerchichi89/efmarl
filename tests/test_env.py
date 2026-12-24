import warnings

import numpy as np

from efmarl.env.basin import MuskingumReach, load_basin
from efmarl.env.cascade import CascadeEnv, EnvCfg
from efmarl.env.events import Scenario, make_event

warnings.filterwarnings("ignore")


def test_muskingum_conserves_volume():
    r = MuskingumReach(8.0, 0.2)
    r.reset(0.0)
    inflow = np.r_[np.zeros(5), np.ones(20), np.zeros(300)]
    out = np.array([r.step(q) for q in inflow])
    assert abs(out.sum() - inflow.sum()) < 1e-6 * inflow.sum() + 1e-6
    assert out.argmax() > inflow.argmax() - 20          # attenuated and delayed


def test_mass_balance_and_no_leakage():
    b, scs = load_basin("configs/basins/rur_2021.yaml")
    env = CascadeEnv(b, EnvCfg())
    ev = make_event(b, Scenario("A", "reference"), np.random.default_rng(0), train=False)
    env.reset(ev, 0)
    s0 = env.s[0]
    for t in range(50):
        env.step([(0.0, 0), (0.0, 0)])
        for bl in env.bulletins.items:
            if bl.hour > env.t:
                assert env.bulletins.latest(env.t) is not bl
    q_in = np.sum(env.hist["qin1"]); q_out = np.sum(env.hist["qout1"])
    assert abs(env.s[0] - (s0 + env.kappa[0] * (q_in - q_out))) < 1e-9


def test_counterfactual_reference_ignores_later_actions():
    b, _ = load_basin("configs/basins/rur_2021.yaml")
    env = CascadeEnv(b, EnvCfg())
    ev = make_event(b, Scenario("A", "reference"), np.random.default_rng(0), train=False)
    refs = []
    for later in (-1.0, 1.0):                           # different actions AFTER t = 10
        env.reset(ev, 0)
        for t in range(70):
            env.step([(later if t > 10 else 0.0, 0), (later if t > 10 else 0.0, 0)])
        refs.append(env.reference_state(10, "counterfactual"))
    assert refs[0] == refs[1]
