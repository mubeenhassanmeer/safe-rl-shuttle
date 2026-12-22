"""Common evaluation harness: run a controller on held-out episodes (random hidden mu / payload / distance)."""
import numpy as np
from env import ShuttleEnv, A_MAX, DT, T_EP

def rollout(ctrl, seed, shield=None, fixed=None, record=False):
    """ctrl(env)->a_cmd (m/s^2). shield applied inside env. Returns metrics dict."""
    env = ShuttleEnv(seed=seed, shield=shield, fixed=fixed); env.reset(seed=seed)
    if hasattr(ctrl, 'reset'): ctrl.reset()
    nsl = 0; over = 0.0; tarr = None; tr = []
    while True:
        a = ctrl(env)
        _, r, _, done, _ = env.step(np.array([a / A_MAX]))
        nsl += env.slip
        over = max(over, -env.e)
        if tarr is None and abs(env.e) < 0.02 and abs(env.v) < 0.02: tarr = env.t
        if record: tr.append((env.t, env.e, env.v, env.ac, env.ar))
        if done: break
    out = dict(mu=env.mu, payload=env.pay, D=env.D, final_err=env.e, final_v=env.v, slips=int(nsl), overshoot=over,
               success=bool(abs(env.e) < 0.02 and abs(env.v) < 0.02), t_arrive=tarr if tarr else np.nan)
    if record: out['trace'] = np.array(tr)
    return out
