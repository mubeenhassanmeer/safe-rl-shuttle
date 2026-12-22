"""MuJoCo model of a 4-way pallet shuttle (planar travel in one axis, 8 wheels on rails).

Representative parameters (NOT a claim about any specific commercial or sponsor design).
All geometry is in metres, mass in kg.  Travel direction is +X.
"""
from dataclasses import dataclass, replace
import mujoco, numpy as np

G = 9.81

@dataclass(frozen=True)
class Params:
    m_shuttle: float = 61.0        # kg, estimate
    m_pallet: float = 21.1         # kg
    m_payload: float = 100.0       # kg
    shuttle_L: float = 1.04        # body length along travel (m)
    shuttle_W: float = 0.84
    body_h: float = 0.12           # body thickness
    wheel_r: float = 0.04          # D80 wheel
    wheel_x: float = 0.40          # wheel contact x offset from centre (front/back pair)
    wheel_y: float = 0.38          # lateral offset
    wheel_w: float = 0.03
    com_h_shuttle: float = 0.10    # CoM height of shuttle above rail (m)
    pallet_h: float = 0.218        # pallet underside height above rail
    payload_com_h: float = 0.50    # payload CoM above rail (carried on pallet)
    payload_offset: float = 0.0    # payload CoM offset along travel dir (m)
    mu: float = 0.40               # wheel/rail friction (assumed)
    tc: float = 0.004              # contact solref time-constant (s): contact softness
    driven: tuple = (2, 3)         # indices of driven wheels (0,1 = front, 2,3 = rear)
    tau_max: float = 6.0           # N m per driven wheel (motor+driver limit, assumed)
    d_roll: float = 0.0006         # N m s/rad passive wheel bearing drag
    dt: float = 0.0005
    solver: str = "Newton"         # Newton | PGS | CG
    cone: str = "pyramidal"        # pyramidal | elliptic

    @property
    def m_total(self): return self.m_shuttle + self.m_pallet + self.m_payload
    def com(self):
        """Combined CoM (x offset, height) relative to wheel-contact plane / centre."""
        mp = self.m_pallet + self.m_payload
        hx = (self.m_payload*self.payload_offset)/self.m_total
        hz = (self.m_shuttle*self.com_h_shuttle + self.m_pallet*(self.pallet_h+0.05)
              + self.m_payload*self.payload_com_h)/self.m_total
        return hx, hz

def build_xml(p: Params) -> str:
    hx, hz = p.com()
    # Single rigid body (shuttle+pallet+payload lumped) with inertia of a box about combined CoM.
    M = p.m_total
    Ix = M*(p.shuttle_W**2 + hz**2*4)/12
    Iy = M*(p.shuttle_L**2 + hz**2*4)/12
    Iz = M*(p.shuttle_L**2 + p.shuttle_W**2)/12
    # wheel geoms: spheres-as-capsule-free cylinders aligned with Y so wheel rolls in X.
    # body frame origin at wheel-contact height; z up. Wheels are explicit hinge bodies (drive + free rolling).
    r = p.wheel_r
    wheels = ""
    for i, (sx, sy) in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
        wheels += f"""
      <body name="w{i}" pos="{sx*p.wheel_x} {sy*p.wheel_y} {r}">
        <joint name="wj{i}" type="hinge" axis="0 1 0" damping="{p.d_roll}"/>
        <geom name="wg{i}" type="cylinder" size="{r} {p.wheel_w/2}" euler="90 0 0" mass="0.6"
              friction="{p.mu} 0.005 0.0001" solref="{p.tc} 1" solimp="0.95 0.99 0.001"/>
      </body>"""
    acts = "".join(f'<motor name="m{i}" joint="wj{i}" gear="1" ctrlrange="-{p.tau_max} {p.tau_max}"/>' for i in range(4))
    return f"""
<mujoco model="shuttle">
  <compiler angle="degree"/>
  <option timestep="{p.dt}" gravity="0 0 -{G}" solver="{p.solver}" cone="{p.cone}" iterations="100" tolerance="1e-10" impratio="10"/>
  <worldbody>
    <geom name="rail" type="plane" size="20 2 0.1" friction="{p.mu} 0.005 0.0001" rgba="0.35 0.37 0.42 1"/>
    <light pos="0 -2 3" dir="0 0.5 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="2 2 3" dir="-0.3 -0.5 -1" diffuse="0.5 0.5 0.5"/>
    <body name="shuttle" pos="0 0 0.002">
      <freejoint name="free"/>
      <inertial pos="{hx} 0 {hz}" mass="{M-2.4}" diaginertia="{Ix} {Iy} {Iz}"/>
      <geom type="box" size="{p.shuttle_L/2} {p.shuttle_W/2} {p.body_h/2}" pos="0 0 0.01" contype="0" conaffinity="0" rgba="0.2 0.5 0.8 .6" mass="1e-6"/>
      <geom name="pallet_vis" type="box" size="0.6 0.5 0.0225" pos="{hx*0} 0 {p.pallet_h+0.02}" contype="0" conaffinity="0" rgba="0.75 0.55 0.3 1" mass="1e-6"/>
      <geom name="payload_vis" type="box" size="0.45 0.4 {(p.payload_com_h-p.pallet_h-0.04)}" pos="{p.payload_offset} 0 {(p.payload_com_h+p.pallet_h+0.04)/2}" contype="0" conaffinity="0" rgba="0.8 0.8 0.85 0.55" mass="1e-6"/>
      {wheels}
    </body>
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>"""
