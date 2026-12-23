"""Unit tests of the solver and of the recorded fields (double precision, small grids). Prints one JSON line; exit 1 on failure."""
import sys, json, math, torch, numpy as np
from hit import Solver, Tracers, random_state
import diag
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; D = torch.float64; R = {}

def abc(sol):
    N = sol.N; x = torch.arange(N, dtype=D, device=dev) * sol.dx; X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
    return torch.stack([torch.sin(Z) + torch.cos(Y), torch.sin(X) + torch.cos(Z), torch.sin(Y) + torch.cos(X)])

# T1: ABC (Beltrami) flow decays as exp(-nu t) exactly
sol = Solver(32, 0.1, 0.0, D, dev); u = abc(sol); uh = torch.stack([sol.to_spec(u[c]) for c in range(3)]); uh0 = uh.clone()
for _ in range(40): sol.step(uh, 0.01)
R["T1_abc_decay_err"] = float((uh - uh0 * math.exp(-0.1 * 0.4)).abs().max() / uh0.abs().max())

# T2: inviscid, unforced: energy conserved; error falls about 8x when dt halves (third order)
def drift(dt, n):
    sol = Solver(32, 0.0, 0.0, D, dev); uh = random_state(sol, 0.5, 2.0, 3); e0 = sol.energy(uh)
    for _ in range(n): sol.step(uh, dt)
    return abs(sol.energy(uh) / e0 - 1)
d1, d2 = drift(0.02, 50), drift(0.01, 100); R["T2_energy_drift"] = d2; R["T2_ratio"] = d1 / max(d2, 1e-300)

# T3: pointwise identity  dG/dt + u.grad G = -G^2 - H + nu lap G + grad f   (smooth forced viscous field)
sol = Solver(48, 0.02, 0.1, D, dev); uh = random_state(sol, 0.5, 2.0, 5); dt = 5e-4
for _ in range(20): sol.step(uh, dt)
a = uh.clone(); sol.step(uh, dt); b = uh.clone(); sol.step(uh, dt); c = uh.clone()
dtu = (c - a) / (2 * dt); uh = b
N = sol.N; x = torch.arange(N, dtype=D, device=dev) * sol.dx; X = torch.stack(torch.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
tr = Tracers(X, N, 6)
class Grid:                      # "tracers" sitting on every grid point: interpolation is then exact
    x = X
    def interp(self, fields): return torch.stack([f.reshape(-1) for f in fields], 1)
rec = diag.record(sol, uh, Grid(), 0.05); col = {n: rec[:, i].double() for i, n in enumerate(diag.COLS)}
U = [sol.to_phys(uh[k]).reshape(-1) for k in range(3)]
res = 0.0; scale = 0.0
for i in range(3):
    for j in range(3):
        lhs = sol.to_phys(1j * sol.k[j] * dtu[i]).reshape(-1)
        for k in range(3): lhs = lhs + U[k] * sol.to_phys(-sol.k[k] * sol.k[j] * uh[i]).reshape(-1)
        G2 = sum(col["G%d%d" % (i, k)] * col["G%d%d" % (k, j)] for k in range(3))
        hk = "H%d%d" % (min(i, j), max(i, j))
        rhs = -G2 - col[hk] + col["VG%d%d" % (i, j)] + col["FG%d%d" % (i, j)]
        res = max(res, float((lhs - rhs).abs().max())); scale = max(scale, float(rhs.abs().max()))
R["T3_identity_rel"] = res / scale
R["T3_force_share"] = float(max(col["FG%d%d" % (i, j)].abs().max() for i in range(3) for j in range(3)) / scale)
R["T3_trH_plus_GG"] = float((col["H00"] + col["H11"] + col["H22"] + sum(col["G%d%d" % (i, j)] * col["G%d%d" % (j, i)] for i in range(3) for j in range(3))).abs().max() / scale)
# ball average tends to the point value as R -> 0 and removes it as R -> large
R["T3_ball4_vs_point"] = float((col["HB4_00"] - col["H00"]).abs().max() / col["H00"].abs().max())
R["T3_gball_trace"] = float((col["GB8_00"] + col["GB8_11"] + col["GB8_22"]).abs().max() / col["G00"].abs().max())
u1 = torch.zeros((3, N, N, N), dtype=D, device=dev); u1[1] = torch.sin(3 * x)[:, None, None]; uh1 = torch.stack([sol.to_spec(u1[c]) for c in range(3)])
rec1 = diag.record(sol, uh1, Grid(), 0.05); c1 = {n: rec1[:, i].double() for i, n in enumerate(diag.COLS)}; gerr = 0.0
for Rb in diag.BALL_G:
    xx = 3 * Rb * 0.05; Bx = 3 * (math.sin(xx) - xx * math.cos(xx)) / xx ** 3
    gerr = max(gerr, float((c1["GB%g_10" % Rb] - Bx * c1["G10"]).abs().max() / c1["G10"].abs().max()), float(c1["GB%g_01" % Rb].abs().max() / c1["G10"].abs().max()))
R["T3_gball_mode"] = gerr

# T4: six-point interpolation against the exact shifted field
sh = torch.tensor([0.37, 0.61, 0.83], dtype=D, device=dev) * sol.dx
F = sol.to_phys(1j * sol.k[1] * uh[0]); Fs = sol.to_phys(1j * sol.k[1] * uh[0] * torch.exp(1j * (sol.k[0] * sh[0] + sol.k[1] * sh[1] + sol.k[2] * sh[2])))
tr = Tracers(X + sh, N, 6); R["T4_interp6_rel"] = float((tr.interp([F])[:, 0] - Fs.reshape(-1)).abs().max() / Fs.abs().max())
tr = Tracers(X + sh, N, 2); R["T4_interp2_rel"] = float((tr.interp([F])[:, 0] - Fs.reshape(-1)).abs().max() / Fs.abs().max())

# T5: tracers in the steady ABC flow against a high-accuracy ODE solution
def run(N, dt, n):
    sol = Solver(N, 0.0, 0.0, D, dev); u = abc(sol); uh = torch.stack([sol.to_spec(u[c]) for c in range(3)])
    x0 = torch.tensor([[1.0, 2.0, 3.0], [0.3, 4.1, 5.2], [2.2, 0.7, 1.9]], dtype=D, device=dev); tr = Tracers(x0.clone(), N, 6)
    for _ in range(n): sol.step(uh, dt, tr)
    return x0.cpu().numpy(), tr.x.cpu().numpy()
def f(y): return np.stack([np.sin(y[:, 2]) + np.cos(y[:, 1]), np.sin(y[:, 0]) + np.cos(y[:, 2]), np.sin(y[:, 1]) + np.cos(y[:, 0])], 1)
x0, x1 = run(32, 0.01, 100)
ref = x0.copy(); hh = 1e-4                       # reference: classical fourth-order Runge-Kutta with a very small step
for _ in range(10000):
    k1 = f(ref); k2 = f(ref + hh / 2 * k1); k3 = f(ref + hh / 2 * k2); k4 = f(ref + hh * k3); ref = ref + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
ref = np.mod(ref, 2 * math.pi)
R["T5_tracer_err"] = float(np.abs(np.mod(x1 - ref + math.pi, 2 * math.pi) - math.pi).max())

lim = dict(T1_abc_decay_err=1e-10, T2_energy_drift=1e-6, T3_identity_rel=2e-5, T3_trH_plus_GG=1e-5, T4_interp6_rel=1e-3, T5_tracer_err=1e-5, T3_gball_trace=1e-5, T3_gball_mode=1e-5)
R["pass"] = all(R[k] < v for k, v in lim.items()) and 6 < R["T2_ratio"] < 10 and R["T3_ball4_vs_point"] < 0.5
print(json.dumps(R)); sys.exit(0 if R["pass"] else 1)
