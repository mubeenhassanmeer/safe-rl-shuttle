import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from env import ShuttleEnv, A_MAX
from safety import Shield

def test_shield_no_slip_no_overshoot_under_adversarial_actions():
    """Random and bang-bang adversarial commands: shield must give 0 slip and no overshoot for any mu>=mu_lo, payload in range."""
    rng = np.random.default_rng(0)
    for ep in range(200):
        env = ShuttleEnv(seed=ep, shield=Shield()); env.reset(seed=ep); over = 0
        mode = ep % 3
        while True:
            u = [rng.uniform(-1, 1), 1.0, rng.choice([-1.0, 1.0])][mode]       # random / always full throttle / bang-bang
            _, _, _, done, _ = env.step(np.array([u])); over = max(over, -env.e)
            if done: break
        assert env.nslip == 0, (ep, env.mu)
        assert over < 1e-3, (ep, over)

def test_unshielded_full_throttle_slips_on_low_mu():
    env = ShuttleEnv(seed=0, fixed=dict(mu=0.15, payload=100, D=2.0)); env.reset()
    for _ in range(40): env.step(np.array([1.0]))
    assert env.nslip > 0
