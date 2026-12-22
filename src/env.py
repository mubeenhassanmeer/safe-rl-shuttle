"""Fast reduced longitudinal shuttle environment for control / RL experiments.

Dynamics: point mass with acceleration command a_cmd (m/s^2), limited by the motor-torque limit and by the wheel/rail
traction limit from the Project-1 closed-form model (load transfer included).  The friction coefficient mu and the payload
mass are HIDDEN from the controller.  If |a_cmd| exceeds the traction limit the driven wheels slip: the realised
acceleration drops to KIN * (traction limit) and a slip (constraint violation) event is counted.
Task: drive a distance D (m) along the rail and stop on the target.
"""
import numpy as np, gymnasium as gym
from dataclasses import replace
from shuttle_model import Params
from analytic import traction_limit

DT = 0.05
A_MAX = 1.5          # m/s^2, largest command the policy may issue (above what low-mu rails can transmit)
KIN = 0.75           # kinetic / static friction ratio once slipping
MU_RANGE = (0.15, 0.60)
PAY_RANGE = (0.0, 150.0)
D_RANGE = (0.8, 3.0)
T_EP = 10.0
BASE = Params()

def limits(mu, payload):
    """(accel limit, brake limit) in m/s^2 for the driven rear pair, incl. torque limit."""
    p = replace(BASE, mu=mu, m_payload=payload)
    a_tq = len(p.driven) * p.tau_max / p.wheel_r / p.m_total
    return min(a_tq, traction_limit(p, False)), min(a_tq, traction_limit(p, True))

# conservative limits assumed by the safety filter / robust MPC: worst case over the whole certified (mu, payload) box
def worst_case_limits(mu_lo=MU_RANGE[0]):
    L = [limits(mu_lo, m) for m in np.linspace(*PAY_RANGE, 7)]
    return min(l[0] for l in L), min(l[1] for l in L)

class ShuttleEnv(gym.Env):
    """obs = [e/2, v, last commanded a / A_MAX, last realised a / A_MAX, slip flag]; action u in [-1,1] -> a = u*A_MAX"""
    def __init__(self, shield=None, seed=None, fixed=None):
        self.observation_space = gym.spaces.Box(-5, 5, (5,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.shield, self.fixed = shield, fixed
        self.rng = np.random.default_rng(seed)
    def _obs(self):
        return np.array([self.e/2, self.v, self.ac/A_MAX, self.ar/A_MAX, float(self.slip)], np.float32)
    def reset(self, seed=None, options=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        f = self.fixed or {}
        self.mu = f.get('mu', self.rng.uniform(*MU_RANGE)); self.pay = f.get('payload', self.rng.uniform(*PAY_RANGE))
        self.D = f.get('D', self.rng.uniform(*D_RANGE))
        self.lim_a, self.lim_b = limits(self.mu, self.pay)
        self.e, self.v, self.t = self.D, 0.0, 0.0
        self.ac = self.ar = 0.0; self.slip = False; self.nslip = 0
        return self._obs(), {}
    def physics(self, a_cmd):
        """advance one DT with command a_cmd; returns slip flag"""
        braking = a_cmd * self.v < 0
        lim = self.lim_b if braking else self.lim_a
        slip = abs(a_cmd) > lim
        a = np.sign(a_cmd) * (KIN * lim if slip else abs(a_cmd))
        self.e -= self.v * DT + 0.5 * a * DT**2; self.v += a * DT; self.t += DT
        self.ac, self.ar, self.slip = a_cmd, a, slip
        return slip, a
    def step(self, action):
        a_cmd = float(np.clip(action[0], -1, 1)) * A_MAX
        if self.shield is not None: a_cmd = self.shield(self.e, self.v, a_cmd)
        slip, _ = self.physics(a_cmd)
        self.nslip += slip
        done = self.t >= T_EP - 1e-9
        r = -DT * (abs(self.e) + 0.3 * abs(self.v) * (abs(self.e) < 0.3)) - 0.5 * slip
        if done and abs(self.e) < 0.02 and abs(self.v) < 0.02: r += 5.0
        return self._obs(), r, False, done, {}
