"""Finite differences, datasets and projections in the frame of the vorticity, shared by the programs for stored subvolumes."""
import numpy as np
from math import factorial
from scipy.ndimage import correlate1d
DATASETS = {"c613": dict(NU=1.732e-4, EPS=1.4245, ETA=1.3819e-3, NG=8192),
            "c1301": dict(NU=4.385e-5, EPS=1.3462, ETA=0.00050026, NG=8192),
            "c1301_s0": dict(NU=4.385e-5, EPS=1.3668, ETA=4.9837e-4, NG=8192),
            "c1301_s1": dict(NU=4.385e-5, EPS=1.2683, ETA=5.0778e-4, NG=8192),
            "c1301_s2": dict(NU=4.385e-5, EPS=1.3536, ETA=4.9958e-4, NG=8192),
            "c1301_s3": dict(NU=4.385e-5, EPS=1.3612, ETA=4.9888e-4, NG=8192),
            "iso1024": dict(NU=0.000185, EPS=0.103, ETA=0.00280, NG=1024),
            "c2550": dict(NU=1.10555e-5, EPS=1.2739, ETA=1.8047e-4, NG=32768)}
ZE = np.array([0, .5, 1, 2, 4, 8, 16, np.inf]); RE = np.array([0, .25, .5, 1, 2, 4, np.inf]); NC = 42
PRIMARY = (18, 19, 20, 21)                       # 2 <= Z < 4 and r in [0,1/4), [1/4,1/2), [1/2,1), [1,2)
PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
EYE = np.eye(3)

def stencil(order, der):
    j = np.arange(-order // 2, order // 2 + 1, dtype=float)
    rhs = np.zeros(len(j)); rhs[der] = factorial(der)
    w = np.linalg.solve(np.stack([j ** k for k in range(len(j))]), rhs)
    return (w + (-1) ** der * w[::-1]) / 2

def fd(f, ax, h, der=1, order=8):
    return correlate1d(f, stencil(order, der) / h ** der, axis=ax, mode='nearest', output=np.float64)

def grad_hess(u, p, h):
    """G[...,i,j] = d u_i / d x_j and the six Hessian components (order of PAIR), float32, whole cube."""
    N = p.shape[0]
    G = np.empty((N, N, N, 3, 3), np.float32); Hs = np.empty((N, N, N, 6), np.float32)
    for i in range(3):
        ui = u[..., i].astype(np.float64)
        for j in range(3): G[..., i, j] = fd(ui, j, h)
    p64 = p.astype(np.float64); dp = [fd(p64, i, h) for i in range(3)]
    for k, (i, j) in enumerate(PAIR):
        Hs[..., k] = fd(p64, i, h, 2) if i == j else fd(dp[i], j, h)
    return G, Hs

def unpack(Hs):
    H = np.empty(Hs.shape[:-1] + (3, 3), np.float64)
    for k, (i, j) in enumerate(PAIR): H[..., i, j] = H[..., j, i] = Hs[..., k]
    return H

def dot(a, b): return np.einsum('...i,...i->...', a, b)
def mv(A, b): return np.einsum('...ij,...j->...i', A, b)

def frame(G, H, nu, eps):
    """All site-wise quantities of the paper's section 2 from G (n,3,3) and H (n,3,3), float64."""
    G = np.asarray(G, np.float64); H = np.asarray(H, np.float64)
    S = (G + G.swapaxes(-1, -2)) / 2; S = S - np.trace(S, axis1=-2, axis2=-1)[..., None, None] * EYE / 3
    w = np.stack([G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]], -1)
    w2 = dot(w, w); e = w / np.sqrt(np.maximum(w2, 1e-300))[..., None]
    Se = mv(S, e); al = dot(Se, e); v = Se - al[..., None] * e
    He = mv(H, e); eHe = dot(e, He); trH = np.trace(H, axis1=-2, axis2=-1)
    SH = np.einsum('...ij,...ij->...', S, H)
    T = -2 * (dot(Se, He) - al * eHe)
    I = -(SH - 2 * dot(Se, He) + al * eHe + al * (trH - eHe) / 2)
    A = -1.5 * al * (eHe - trH / 3)
    Ks = 0.5 * np.einsum('...ij,...ij->...', S, S)
    KSM = eps / (4 * nu); Z = (w2 / 2) / (2 * KSM); r = (Ks / KSM) / np.maximum(Z, 1e-300)
    return dict(S=S, w=w, w2=w2, e=e, Se=Se, al=al, v=v, He=He, T=T, I=I, A=A, Bp=-SH, y=al * w2 / 4, Ks=Ks,
                Q=w2 / 4 - Ks, Z=Z, r=r)

def cell_index(Z, r):
    iz = np.clip(np.searchsorted(ZE, Z, side='right') - 1, 0, 6); ir = np.clip(np.searchsorted(RE, r, side='right') - 1, 0, 5)
    return iz * 6 + ir
