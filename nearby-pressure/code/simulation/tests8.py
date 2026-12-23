"""Unit tests of the additions for the continuation runs (CPU or GPU): python tests8.py [device].  Prints one JSON line; exit 0 only if all pass."""
import sys, os, json, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hit import Solver, Tracers, random_state
import diag, diag8
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; EPS = 0.103; R = {}
def setup(N, dtype=torch.float32, seed=3):
    eta = 2.0 / (N / 3.0); nu = (eta ** 4 * EPS) ** (1 / 3.0); sol = Solver(N, nu, EPS, dtype, dev); uh = random_state(sol, 0.7, 2.5, seed)
    for _ in range(3): sol.step(uh, 0.2 * sol.cfl_dt(uh, 0.6))
    g = torch.Generator(device="cpu").manual_seed(5); x = (torch.rand((400, 3), generator=g, dtype=torch.float64) * 2 * math.pi).to(dev)
    return sol, uh, Tracers(x, N, 6), eta
# 1. the stored columns are those of the earlier runs
sol, uh, tr, eta = setup(48); a = diag.record(sol, uh, tr, eta); b = diag8.record8(sol, uh, tr, eta)
R["same_columns"] = float((a[:, :diag8.NCOL] - b).abs().max() / b.abs().max()); ok1 = R["same_columns"] < 1e-6 and list(diag.COLS[:diag8.NCOL]) == diag8.COLS8
# 2. the ladder reproduces the ball averages of the earlier runs at 4, 8 and 16 eta
x = diag8.aux0(sol, uh, tr, eta); ci = {c: i for i, c in enumerate(diag8.COLS8)}; ai = {c: i for i, c in enumerate(diag8.AUX)}; err = 0.0
for Rr in (4.0, 8.0, 16.0):
    k = min(range(len(diag8.LADDER)), key=lambda q: abs(diag8.LADDER[q] - Rr)); assert abs(diag8.LADDER[k] - Rr) < 1e-9
    for p in diag.PAIR:
        u, v = x[:, ai["HL%d_%d%d" % ((k,) + p)]], b[:, ci["HB%g_%d%d" % ((Rr,) + p)]]; err = max(err, float((u - v).abs().max() / v.abs().max()))
R["ladder_nodes"] = err; ok2 = err < 1e-5
# 3. ball average keeps a constant and the mean
F = torch.full((48, 48, 48), 2.5, dtype=sol.rd, device=dev); c = diag8.ball_average(sol, F, 8 * eta); w2, s2, gw2 = diag8.squares(sol, uh); m = diag8.ball_average(sol, w2, 8 * eta)
R["constant"] = float((c - 2.5).abs().max()); R["mean"] = abs(float(m.mean() / w2.mean()) - 1); ok3 = R["constant"] < 1e-5 and R["mean"] < 1e-4
# identities: <omega^2> = 2 <S:S> (homogeneous), omega^2 from the columns
R["w2_2s2"] = abs(float(w2.mean() / (2 * s2.mean())) - 1); ok3 = ok3 and R["w2_2s2"] < 1e-3
G = b[:, :9].double().reshape(-1, 3, 3); w = torch.stack([G[:, 2, 1] - G[:, 1, 2], G[:, 0, 2] - G[:, 2, 0], G[:, 1, 0] - G[:, 0, 1]], 1)
R["w2_point"] = float(((w * w).sum(1) - x[:, ai["W2"]].double()).abs().max() / (w * w).sum(1).max()); ok3 = ok3 and R["w2_point"] < 0.05
# 4. Gaussian vortex tube: the vorticity length equals the core radius r_c (omega^2 ~ exp(-rho^2 / r_c^2))
N = 96; s4 = Solver(N, 1e-3, EPS, torch.float64, dev); h = 2 * math.pi / N; rc = 5 * h; ax = torch.arange(N, dtype=torch.float64, device=dev) * h - math.pi
X, Y = torch.meshgrid(ax, ax, indexing="ij"); wz = torch.exp(-(X ** 2 + Y ** 2) / (2 * rc ** 2))[:, :, None].expand(N, N, N).contiguous(); wz = wz - wz.mean()
wh = s4.to_spec(wz); k2 = torch.clamp(s4.k2, min=1.0); u4 = torch.stack([1j * s4.k[1] * wh / k2, -1j * s4.k[0] * wh / k2, torch.zeros_like(wh)]) * s4.mask
t4 = Tracers(torch.tensor([[math.pi, math.pi, math.pi]], dtype=torch.float64, device=dev), N, 6); eta4 = h      # centre of the tube; "eta" = one grid step here
import diag8 as D; D_L = D.LEN_R
y = diag8.aux0(s4, u4, t4, eta4)[0]; l8 = math.sqrt(float(y[ai["W2B8"]] / y[ai["GW2B8"]])); l16 = math.sqrt(float(y[ai["W2B16"]] / y[ai["GW2B16"]]))
R["tube_len_over_rc"] = [l8 / rc, l16 / rc]; ok4 = abs(l16 / rc - 1) < 0.08 and abs(l8 / rc - 1) < 0.25
R["pass"] = bool(ok1 and ok2 and ok3 and ok4); R["parts"] = [bool(ok1), bool(ok2), bool(ok3), bool(ok4)]
print(json.dumps(R)); sys.exit(0 if R["pass"] else 1)
