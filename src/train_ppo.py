"""Train PPO policies: (a) plain (slip is only a soft penalty), (b) shielded (safety filter in the loop). CPU, ~minutes."""
import sys, time, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from env import ShuttleEnv
from safety import Shield
torch.set_num_threads(2)
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 600_000
kind = sys.argv[1]
mk = lambda i: (lambda: ShuttleEnv(seed=1000 + i, shield=Shield() if kind == 'shielded' else None))
venv = DummyVecEnv([mk(i) for i in range(8)])
model = PPO('MlpPolicy', venv, n_steps=256, batch_size=512, learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, ent_coef=0.003,
            policy_kwargs=dict(net_arch=[128, 128]), seed=0, device='cpu', verbose=0)
t = time.time(); model.learn(STEPS); print(kind, 'trained', STEPS, 'steps in', round(time.time() - t), 's')
model.save(f'../results/ppo_{kind}')
