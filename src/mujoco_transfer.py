"""Sim-to-sim check: run the controllers (designed / trained on the reduced model) on the Project-1 MuJoCo shuttle.
The reduced model's traction limit is a closed-form estimate; MuJoCo uses soft contact friction, wheel inertia, load transfer,
and torque-controlled wheels, so this is a genuine (if still simulated) model mismatch."""
import sys, numpy as np, pandas as pd, mujoco
from dataclasses import replace
from stable_baselines3 import PPO
from shuttle_model import Params
from sim import Shuttle
from env import DT, A_MAX, T_EP, MU_RANGE, PAY_RANGE, D_RANGE, limits, worst_case_limits
from mpc import MPC
from safety import Shield

class MJEnv:
    def __init__(self, mu, payload, D):
        self.p = replace(Params(), mu=mu, m_payload=payload)
        self.S = Shuttle(self.p); self.D = D; self.M = self.p.m_total
        self.nsub = int(round(DT / self.p.dt)); self.r = self.p.wheel_r
        self.t = 0.0; self.ac = self.ar = 0.0; self.slip = False; self.nslip = 0; self.over = 0.0
        self.mu, self.pay = mu, payload
    @property
    def e(self): return self.D - self.S.x()
    @property
    def v(self): return self.S.v()
    def _obs(self): return np.array([self.e/2, self.v, self.ac/A_MAX, self.ar/A_MAX, float(self.slip)], np.float32)
    def step(self, a_cmd):
        S, d, p = self.S, self.S.d, self.p
        tau = np.clip(a_cmd * self.M * self.r / len(p.driven), -p.tau_max, p.tau_max)
        for i in range(4): d.ctrl[i] = tau if i in p.driven else 0.0
        v0 = self.v; slip = False
        for k in range(self.nsub):
            mujoco.mj_step(S.m, d)
        v = self.v
        if abs(v) > 0.05 or abs(v0) > 0.05:
            for i in p.driven:
                s = (d.qvel[S.vadr[i]] * self.r - v) / max(abs(v), 0.05)
                if abs(s) > 0.10: slip = True
        self.ar = (v - v0) / DT; self.ac = a_cmd; self.slip = slip; self.nslip += slip; self.t += DT
        self.over = max(self.over, -self.e)

class MPCctl:
    def __init__(s, kind, env):
        s.m = MPC(*limits(0.4, 100.0)) if kind == 'nominal' else MPC(*worst_case_limits())
    def __call__(s, env): return s.m(env.e, env.v)
class PPOctl:
    def __init__(s, path): s.m = PPO.load(path, device='cpu')
    def __call__(s, env): return float(s.m.predict(env._obs(), deterministic=True)[0][0]) * A_MAX

def episode(ctrl, shield, mu, pay, D):
    env = MJEnv(mu, pay, D); tarr = None
    for _ in range(int(T_EP / DT)):
        a = ctrl(env)
        if shield is not None: a = shield(env.e, env.v, a)
        env.step(a)
        if tarr is None and abs(env.e) < 0.02 and abs(env.v) < 0.02: tarr = env.t
    return dict(mu=mu, payload=pay, D=D, final_err=env.e, final_v=env.v, slip_steps=env.nslip, overshoot=env.over,
                success=bool(abs(env.e) < 0.02 and abs(env.v) < 0.02), t_arrive=tarr if tarr else np.nan)

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    rng = np.random.default_rng(777)
    eps = [(rng.uniform(*MU_RANGE), rng.uniform(*PAY_RANGE), rng.uniform(*D_RANGE)) for _ in range(N)]
    eps += [(0.15, 100.0, 2.0), (0.15, 0.0, 2.0), (0.15, 150.0, 2.0)]      # low-friction stress cases
    cfg = [('MPC-nominal', lambda e: MPCctl('nominal', e), False), ('MPC-robust', lambda e: MPCctl('robust', e), False),
           ('PPO', lambda e: PPOctl('../results/ppo_plain'), False), ('PPO+filter (deploy only)', lambda e: PPOctl('../results/ppo_plain'), True),
           ('PPO shielded-trained+filter', lambda e: PPOctl('../results/ppo_shielded'), True), ('MPC-nominal+filter', lambda e: MPCctl('nominal', e), True)]
    rows = []
    for name, mk, sh in cfg:
        for (mu, pay, D) in eps:
            r = episode(mk(None), Shield() if sh else None, mu, pay, D); r['controller'] = name; rows.append(r)
        print(name, 'done', flush=True)
    df = pd.DataFrame(rows); df.to_csv('../results/mujoco_episodes.csv', index=False)
    tab = df.groupby('controller', sort=False).agg(success=('success', 'mean'), episodes_with_slip=('slip_steps', lambda x: (x > 0).mean()),
        mean_slip_steps=('slip_steps', 'mean'), overshoot_mm=('overshoot', lambda x: 1000 * x.mean()),
        final_err_mm=('final_err', lambda x: 1000 * np.abs(x).mean()), t_arrive_s=('t_arrive', 'mean')).round(3)
    tab.to_csv('../results/mujoco_summary.csv'); open('../results/mujoco_summary.md', 'w', encoding='utf-8').write(tab.to_markdown()); print(tab.to_string())
