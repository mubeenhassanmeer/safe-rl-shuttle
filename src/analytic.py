"""Reduced-order (quasi-static planar rigid body) model used as an independent cross-check of the MuJoCo results.
Load transfer, traction limit, tipping onset and E-stop distance in closed form."""
from shuttle_model import Params, G

def _geom(p: Params):
    hx, hz = p.com()
    return p.wheel_x - hx, p.wheel_x + hx, hz     # bf, br, hz

def tip_accel(p: Params):
    """Smallest |a| at which a wheel pair unloads (either direction); returns (accelerating, braking)."""
    bf, br, hz = _geom(p)
    return G*br/hz, G*bf/hz      # accel tips rear->front pair unload: N_f=0 when a=g*br/hz ; braking: N_r=0 when |a|=g*bf/hz

def pair_loads(p: Params, a):
    """Normal load (N) on front and rear wheel pairs for body acceleration a (signed, +x)."""
    bf, br, hz = _geom(p); M = p.m_total
    Nr = M*(bf*G + hz*a)/(bf+br)
    return M*G - Nr, Nr

def traction_limit(p: Params, braking: bool):
    """Largest |a| the driven wheels can transmit without sliding (load transfer included).
    driven set -> fraction of front/rear load that is driven."""
    bf, br, hz = _geom(p); M = p.m_total
    nf = sum(1 for i in p.driven if i < 2)/2.0      # fraction of the front pair that is driven
    nr = sum(1 for i in p.driven if i >= 2)/2.0
    mu = p.mu
    # M|a| = mu (nf Nf + nr Nr), with Nf,Nr linear in a
    sgn = -1.0 if braking else 1.0
    # Nf = M(br G - hz a)/(bf+br); Nr = M(bf G + hz a)/(bf+br); a = sgn*A
    L = bf+br
    num = mu*(nf*br + nr*bf)*G
    den = L - mu*hz*sgn*(nr - nf)
    return num/den

def estop(p: Params, v0=0.5, brake_torque=None):
    """E-stop braking distance with torque-limited braking on the driven wheels and traction limit."""
    bt = p.tau_max if brake_torque is None else brake_torque
    a_tq = len(p.driven)*bt/p.wheel_r/p.m_total
    a = min(a_tq, traction_limit(p, True))
    return v0**2/(2*a), a
