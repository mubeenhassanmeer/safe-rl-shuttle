"""Safety filter (discrete-time control-barrier-style shield) for longitudinal travel.

Guarantees, under the certified assumption mu >= MU_LO and payload in PAY_RANGE:
 (1) no wheel slip: |a| <= worst-case traction limit (accel / brake separately), and
 (2) no overshoot: the shuttle can always still stop before the target using the worst-case braking limit
     (condition v'^2 / (2 A_b) <= e' one step ahead, with a 10 % margin on A_b).
The filter returns the admissible acceleration closest to the requested one."""
import numpy as np
from env import DT, A_MAX, MU_RANGE, worst_case_limits

class Shield:
    def __init__(self, mu_lo=MU_RANGE[0], margin=0.9):
        self.Aa, self.Ab = worst_case_limits(mu_lo)
        self.Ab_eff = self.Ab * margin
        self.n_intervene = 0; self.n_calls = 0
    def _ok(self, e, v, a):
        e2 = e - v * DT - 0.5 * a * DT**2; v2 = v + a * DT
        if v2 <= 0: return e2 >= -1e-3                     # not moving toward the target: only forbid sitting past it
        return e2 >= 0 and v2**2 / (2 * self.Ab_eff) <= e2 + 1e-9
    def __call__(self, e, v, a_req):
        self.n_calls += 1
        lo, hi = (-self.Ab, self.Aa) if v >= 0 else (-self.Aa, self.Ab)
        a = float(np.clip(a_req, lo, hi))
        if not self._ok(e, v, a):
            for c in np.linspace(a, lo, 80):
                if self._ok(e, v, c): a = float(c); break
            else: a = lo
        if abs(a - a_req) > 1e-6: self.n_intervene += 1
        return a
