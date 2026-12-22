"""Held-out comparison of controllers on the reduced env (hidden mu, payload, distance). Seeds 50000+ never used in training."""
import sys, json, numpy as np, pandas as pd
from stable_baselines3 import PPO
from env import ShuttleEnv, A_MAX, limits, worst_case_limits, MU_RANGE
from mpc import MPC
from safety import Shield
from evaluate import rollout

N = 300
class MPCnom:                      # assumes nominal mu=0.4, payload=100 (what a designer would tune on)
    def __init__(s): s.m = MPC(*limits(0.4, 100.0))
    def __call__(s, env): return s.m(env.e, env.v)
class MPCrob:                      # worst-case limits
    def __init__(s): s.m = MPC(*worst_case_limits())
    def __call__(s, env): return s.m(env.e, env.v)
class MPCoracle:                   # knows the hidden mu and payload (upper bound on achievable performance)
    def __call__(s, env): return MPC(env.lim_a * 0.98, env.lim_b * 0.98)(env.e, env.v)
class Pol:
    def __init__(s, path): s.m = PPO.load(path, device='cpu')
    def __call__(s, env):
        return float(s.m.predict(env._obs(), deterministic=True)[0][0]) * A_MAX

rows = []
def run(name, ctrl_fn, shielded, fixed=None, tag='random'):
    for i in range(N):
        sh = Shield() if shielded else None
        r = rollout(ctrl_fn(), 50000 + i, shield=sh, fixed=fixed)
        r.update(controller=name, scenario=tag, interventions=sh.n_intervene if sh else 0); rows.append(r)
cfgs = [('MPC-nominal', MPCnom, False), ('MPC-robust', MPCrob, False), ('MPC-oracle (knows mu)', MPCoracle, False),
        ('PPO', lambda: Pol('../results/ppo_plain'), False), ('PPO+filter (deploy only)', lambda: Pol('../results/ppo_plain'), True),
        ('PPO shielded-trained+filter', lambda: Pol('../results/ppo_shielded'), True),
        ('MPC-nominal+filter', MPCnom, True)]
for n, f, s in cfgs:
    run(n, f, s); print(n, 'done', flush=True)
    run(n, f, s, fixed=dict(mu=0.15), tag='low-mu 0.15'); 
df = pd.DataFrame(rows); df.to_csv('../results/eval_episodes.csv', index=False)
g = df.groupby(['scenario', 'controller'], sort=False)
tab = g.agg(success=('success', 'mean'), episodes_with_slip=('slips', lambda x: (x > 0).mean()), mean_slip_steps=('slips', 'mean'),
            overshoot_mm=('overshoot', lambda x: 1000 * x.mean()), final_err_mm=('final_err', lambda x: 1000 * np.abs(x).mean()),
            t_arrive_s=('t_arrive', 'mean'), interventions=('interventions', 'mean')).round(3)
tab.to_csv('../results/eval_summary.csv'); open('../results/eval_summary.md', 'w', encoding='utf-8').write(tab.to_markdown())
print(tab.to_string())
