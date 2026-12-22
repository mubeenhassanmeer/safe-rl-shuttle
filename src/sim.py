"""Simulation experiments on the shuttle MuJoCo model."""
import numpy as np, mujoco
from dataclasses import replace
from shuttle_model import Params, build_xml, G

class Shuttle:
    def __init__(self, p: Params):
        self.p = p
        self.m = mujoco.MjModel.from_xml_string(build_xml(p))
        self.d = mujoco.MjData(self.m)
        self.bid = self.m.body('shuttle').id
        self.wid = [self.m.body(f'w{i}').id for i in range(4)]
        self.jid = [self.m.joint(f'wj{i}').id for i in range(4)]
        self.vadr = [self.m.jnt_dofadr[j] for j in self.jid]
        self.gid = [self.m.geom(f'wg{i}').id for i in range(4)]
        self.rail = self.m.geom('rail').id
        self.settle()
    def settle(self, t=0.5):
        for _ in range(int(t/self.p.dt)): mujoco.mj_step(self.m, self.d)
        self.d.qvel[:] = 0
        self.x0 = self.d.qpos[0]
    def normal_forces(self):
        """Per-wheel normal force from contact list."""
        N = np.zeros(4); f6 = np.zeros(6)
        for c in range(self.d.ncon):
            con = self.d.contact[c]
            for i, g in enumerate(self.gid):
                if (con.geom1 == g and con.geom2 == self.rail) or (con.geom2 == g and con.geom1 == self.rail):
                    mujoco.mj_contactForce(self.m, self.d, c, f6); N[i] += f6[0]
        return N
    def x(self): return self.d.qpos[0] - self.x0
    def v(self): return self.d.qvel[0]
    def pitch(self):
        q = self.d.qpos[3:7]; w, xq, y, z = q
        return np.degrees(np.arcsin(np.clip(2*(w*y - z*xq), -1, 1)))

def profile(t, D, vmax, a, dcc):
    """Trapezoid velocity profile. returns v_ref(t), x_ref(t)."""
    ta = vmax/a; td = vmax/dcc
    da = 0.5*a*ta**2; dd = 0.5*dcc*td**2
    if da + dd > D:     # triangular
        vp = np.sqrt(2*D*a*dcc/(a+dcc)); ta = vp/a; td = vp/dcc; tc = 0; vmax = vp
        da = 0.5*a*ta**2; dd = 0.5*dcc*td**2
    else:
        tc = (D - da - dd)/vmax
    T = ta + tc + td
    if t < ta: return a*t, 0.5*a*t*t, T
    if t < ta+tc: return vmax, da + vmax*(t-ta), T
    if t < T: s = t-ta-tc; return vmax - dcc*s, da + vmax*tc + vmax*s - 0.5*dcc*s*s, T
    return 0.0, D, T

def run_move(p: Params, D=1.2, vmax=0.5, a=0.3, dcc=1.0, kp=8.0, ki=40.0, brake_extra=1.5, log=False):
    """Velocity-profile feedforward + wheel-speed PI, no position feedback. Returns metrics dict."""
    S = Shuttle(p); m, d = S.m, S.d
    r = p.wheel_r; dr = list(p.driven)
    integ = np.zeros(4); t = 0.0; dt = p.dt
    _, _, T = profile(0, D, vmax, a, dcc)
    Tend = T + brake_extra
    maxslip = 0.0; taumax = 0.0; maxpitch = 0.0; minN = 1e9; rec = []
    nsteps = int(Tend/dt)
    for k in range(nsteps):
        vref, xref, _ = profile(t, D, vmax, a, dcc)
        v = S.v()
        for i in range(4):
            if i in dr:
                w = d.qvel[S.vadr[i]]            # wheel rate; sign: forward x => negative about +y? check below
                werr = vref/r - w                # hinge axis +y: rolling +x gives w = +v/r
                integ[i] += werr*dt
                tau = kp*werr + ki*integ[i]
                tau_c = np.clip(tau, -p.tau_max, p.tau_max)
                if tau != tau_c: integ[i] -= (tau - tau_c)/ki*0.5   # anti-windup
                d.ctrl[i] = tau_c
                taumax = max(taumax, abs(tau_c))
            else:
                d.ctrl[i] = 0.0
        mujoco.mj_step(m, d); t += dt
        if k % 20 == 0:
            if abs(v) > 0.05:
                for i in dr:
                    s = (d.qvel[S.vadr[i]]*r - v)/max(abs(v), 0.05)
                    maxslip = max(maxslip, abs(s))
            maxpitch = max(maxpitch, abs(S.pitch()))
            minN = min(minN, S.normal_forces().min())
            if log: rec.append((t, vref, v, xref, S.x(), S.pitch()))
    out = dict(final_err=S.x() - D, final_v=S.v(), maxslip=maxslip, tau_peak=taumax, pitch_max=maxpitch, minN=minN, T=T)
    if log: out['log'] = np.array(rec)
    return out

def estop_distance(p: Params, v0=0.5, brake_torque=None):
    """Wheels rolling at v0; drive torque is replaced by a Coulomb brake (joint friction loss, hard constraint) on the
    driven wheels.  Returns (stopping distance, equivalent constant deceleration v0^2/2d)."""
    bt = p.tau_max if brake_torque is None else brake_torque
    S = Shuttle(p); m, d = S.m, S.d; r = p.wheel_r
    for i in p.driven:
        k = S.vadr[i]
        m.dof_frictionloss[k] = bt; m.dof_solref[k] = [0.004, 1]; m.dof_solimp[k] = [0.99, 0.99, 0.001, 0.5, 2]
    d.qvel[0] = v0
    for i in range(4): d.qvel[S.vadr[i]] = v0/r
    mujoco.mj_forward(m, d)
    x0 = d.qpos[0]; t = 0.0
    while d.qvel[0] > 0.01 and t < 20:
        mujoco.mj_step(m, d); t += p.dt
    dist = d.qpos[0] - x0
    return dist, v0**2/(2*dist)

def tipping_accel(p: Params, direction=+1, a_start=None, da=0.05, hold=0.4, amax=40.0, thresh=0.01):
    """direction=+1: accelerating along +x (front pair unloads); -1: braking (rear pair unloads).
    Quasi-static tipping onset.  Wheels are locked (high friction + hinge damping) and a horizontal inertial
    (d'Alembert) force M*a is applied at the combined CoM.  `a` is raised in small steps (each held `hold` s so the
    response settles); onset = first acceleration at which one wheel pair carries < `thresh` of the weight.
    The approach phase (a_start) is ramped quickly and settled, to avoid exciting the pitch mode."""
    p2 = replace(p, mu=5.0)
    S = Shuttle(p2); m, d = S.m, S.d
    for i in range(4): m.dof_damping[S.vadr[i]] = 1e4
    M = p.m_total; dt = p.dt
    if a_start is None:
        hx, hz = p.com()
        a_start = 0.7*G*(p.wheel_x + direction*hx)/hz
    def push(a, T):
        """Hold acceleration a for T s; return True if the settled (last 25 %) mean pair load is below threshold."""
        n = int(T/dt); acc = []
        for k in range(n):
            d.qfrc_applied[:] = 0
            mujoco.mj_applyFT(m, d, np.array([-direction*M*a, 0, 0]), np.zeros(3), d.subtree_com[S.bid].copy(), S.bid, d.qfrc_applied)
            mujoco.mj_step(m, d)
            if k > 0.75*n and k % 20 == 0:
                N = S.normal_forces(); acc.append((N[:2].sum(), N[2:].sum()))
        Nm = np.mean(acc, axis=0)
        return bool(Nm.min() < thresh*M*G)
    push(a_start, 2.0)
    a = a_start
    while a < amax:
        a += da
        if push(a, hold): return a - da/2
    return np.nan
