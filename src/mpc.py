"""Receding-horizon MPC for the double integrator  e' = -v, v' = a,  |a| <= a_lim  (bounded least squares, no external QP solver)."""
import numpy as np
from scipy.optimize import lsq_linear
from env import DT, A_MAX, limits

class MPC:
    def __init__(self, a_acc, a_brk, N=40, we=1.0, wv=0.4, wu=0.02, wT=50.0):
        self.Aa, self.Ab, self.N = a_acc, a_brk, N
        k = np.arange(1, N + 1)
        # v_k = v0 + DT*cumsum(u);  e_k = e0 - DT*sum_{j<k} v_j - ...   build by lower-triangular matrices
        L = np.tril(np.ones((N, N)))
        self.Gv = DT * L                                     # v_k response to u
        Ge = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1):
                # e_{i+1} = e_i - v_i DT - 0.5 u_i DT^2 ; contribution of u_j to e_{i+1}
                nsteps = i - j
                Ge[i, j] = -(0.5 * DT**2 + nsteps * DT**2)
        self.Ge = Ge
        self.k = k
        w = np.sqrt(we) * np.ones(N); w[-1] = np.sqrt(wT)
        self.we_vec = w; self.wv = np.sqrt(wv) * np.ones(N); self.wv[-1] = np.sqrt(wT); self.wu = np.sqrt(wu)
    def __call__(self, e, v, a_prev=None):
        N = self.N; k = np.arange(1, N + 1)
        e_free = e - v * DT * k          # free response of e
        v_free = v * np.ones(N)
        A = np.vstack([self.we_vec[:, None] * self.Ge, self.wv[:, None] * self.Gv, self.wu * np.eye(N)])
        b = -np.concatenate([self.we_vec * e_free, self.wv * v_free, np.zeros(N)])
        lb = -self.Ab * np.ones(N) if v >= 0 else -self.Aa * np.ones(N)
        ub = self.Aa * np.ones(N) if v >= 0 else self.Ab * np.ones(N)
        sol = lsq_linear(A, b, bounds=(lb, ub), method='bvls')
        return float(sol.x[0])
