import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env import A_MAX, limits, worst_case_limits
from evaluate import rollout
from mpc import MPC
from safety import Shield
ppo = PPO.load('../results/ppo_plain', device='cpu'); pps = PPO.load('../results/ppo_shielded', device='cpu')
nom = MPC(*limits(0.4, 100.0))
cases = {'MPC (nominal mu)': (lambda e: nom(e.e, e.v), None), 'PPO': (lambda e: float(ppo.predict(e._obs(), deterministic=True)[0][0]) * A_MAX, None),
         'PPO + safety filter': (lambda e: float(ppo.predict(e._obs(), deterministic=True)[0][0]) * A_MAX, Shield()),
         'PPO shielded-trained + filter': (lambda e: float(pps.predict(e._obs(), deterministic=True)[0][0]) * A_MAX, Shield())}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
fx = dict(mu=0.15, payload=100.0, D=2.0)
for k, (c, sh) in cases.items():
    tr = rollout(c, 1, shield=sh, fixed=fx, record=True)['trace']
    ax[0].plot(tr[:, 0], fx['D'] - tr[:, 1], label=k); ax[1].plot(tr[:, 0], tr[:, 2]); ax[2].plot(tr[:, 0], tr[:, 3])
la, lb = limits(0.15, 100.0)
ax[2].axhline(la, color='k', ls='--', lw=.8); ax[2].axhline(-lb, color='k', ls='--', lw=.8)
ax[0].set(xlabel='t (s)', ylabel='position (m)', xlim=(0, 8), title='Travel 2 m on a low-friction rail (mu = 0.15)')
ax[1].set(xlabel='t (s)', ylabel='speed (m/s)', xlim=(0, 8)); ax[2].set(xlabel='t (s)', ylabel='commanded accel (m/s$^2$)', xlim=(0, 8), title='dashed: true traction limit')
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig('../figures/fig1_traces.png', dpi=150)
for name, f in [('eval', '../results/eval_episodes.csv'), ('mujoco', '../results/mujoco_episodes.csv')]:
    df = pd.read_csv(f)
    if name == 'eval': df = df[df.scenario == 'random']; df['slip_steps'] = df['slips']
    g = df.groupby('controller', sort=False).agg(slip=('slip_steps', lambda x: (x > 0).mean() * 100), t=('t_arrive', 'mean'))
    g = g.drop([i for i in g.index if 'oracle' in i], errors='ignore')
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); y = np.arange(len(g))
    ax[0].barh(y, g.slip, color='#c0392b'); ax[0].set_yticks(y, g.index, fontsize=7); ax[0].set(xlabel='% episodes with wheel slip'); ax[0].invert_yaxis()
    ax[1].barh(y, g.t, color='#2c7fb8'); ax[1].set_yticks(y, []); ax[1].set(xlabel='mean time to arrive within 2 cm / 2 cm/s (s)'); ax[1].invert_yaxis()
    plt.suptitle('Reduced model (300 held-out episodes)' if name == 'eval' else 'Project-1 MuJoCo model (63 episodes, sim-to-sim)', fontsize=9)
    plt.tight_layout(); plt.savefig(f'../figures/fig_{name}.png', dpi=150)
