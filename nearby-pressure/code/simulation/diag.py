"""Fields recorded at the tracers, and samples on the grid."""
import math, torch
from hit import PAIR
BALL_R = (4.0, 8.0, 16.0, 40.0)          # ball radii, Kolmogorov lengths
SIG = (2.0, 4.0, 8.0)              # Gaussian widths, Kolmogorov lengths
BALL_G = (8.0, 16.0)
COLS = (["G%d%d" % (i, j) for i in range(3) for j in range(3)] + ["H%d%d" % p for p in PAIR]
        + ["HB%g_%d%d" % ((R,) + p) for R in BALL_R for p in PAIR]
        + ["VG%d%d" % (i, j) for i in range(3) for j in range(3)] + ["FG%d%d" % (i, j) for i in range(3) for j in range(3)]
        + ["wbar%g_%d" % (sg, c) for sg in SIG for c in range(3)] + ["gOm%g_%d" % (sg, c) for sg in SIG for c in range(3)]
        + ["GB%g_%d%d" % (R, i, j) for R in BALL_G for i in range(3) for j in range(3)])

def ball_transfer(x):
    """Fourier transfer function of the average over a ball, x = k R."""
    x = torch.clamp(x, min=1e-4)
    return torch.where(x < 1e-2, 1 - x * x / 10, 3 * (torch.sin(x) - x * torch.cos(x)) / x ** 3)

def pressure_hat(sol, uh):
    """p_hat from grad^2 p = 2Q, Q = -G_ij G_ji / 2 (per unit mass), truncated like the velocity."""
    Q = None
    for (i, j) in PAIR:
        a = sol.to_phys(1j * sol.k[j] * uh[i])
        b = a if i == j else sol.to_phys(1j * sol.k[i] * uh[j])
        term = a * b * (1.0 if i == j else 2.0); Q = term if Q is None else Q + term
        del a, b, term
    ph = sol.to_spec(Q); del Q                      # this is G_ij G_ji = -2Q, so grad^2 p = -(G_ij G_ji)
    ph *= sol.mask; ph /= torch.clamp(sol.k2, min=1.0)   # p_hat = +(GijGji)_hat / k^2
    return ph

def field_list(sol, uh, eta):
    """Generator of (name, real field) for every recorded column except the force gradient."""
    for i in range(3):
        for j in range(3): yield "G%d%d" % (i, j), sol.to_phys(1j * sol.k[j] * uh[i])
    ph = pressure_hat(sol, uh)
    for (i, j) in PAIR: yield "H%d%d" % (i, j), sol.to_phys(-sol.k[i] * sol.k[j] * ph)
    kk = torch.sqrt(sol.k2)
    for R in BALL_R:
        pf = ph * ball_transfer(kk * (R * eta))
        for (i, j) in PAIR: yield "HB%g_%d%d" % (R, i, j), sol.to_phys(-sol.k[i] * sol.k[j] * pf)
        del pf
    del ph
    for i in range(3):
        for j in range(3): yield "VG%d%d" % (i, j), sol.to_phys((-sol.nu) * sol.k2 * (1j * sol.k[j] * uh[i]))
    Om = None
    for c in range(3):
        w = sol.to_phys(sol.curl_c(uh, c)); Om = 0.5 * w * w if Om is None else Om + 0.5 * w * w; del w
    Oh = sol.to_spec(Om); del Om; Oh *= sol.mask
    for sg in SIG:
        g = torch.exp(-0.5 * sol.k2 * (sg * eta) ** 2)
        for c in range(3): yield "wbar%g_%d" % (sg, c), sol.to_phys(sol.curl_c(uh, c) * g)
    for sg in SIG:
        g = torch.exp(-0.5 * sol.k2 * (sg * eta) ** 2)
        for c in range(3): yield "gOm%g_%d" % (sg, c), sol.to_phys(1j * sol.k[c] * Oh * g)
    for R in BALL_G:
        bt = ball_transfer(kk * (R * eta))
        for i in range(3):
            for j in range(3): yield "GB%g_%d%d" % (R, i, j), sol.to_phys(1j * sol.k[j] * uh[i] * bt)
        del bt

def force_gradient(sol, uh, x):
    """Exact gradient of f = A u_low at the positions x (M,3): columns FG_ij = d f_i / d x_j."""
    lo = uh[:, sol.fi[0], sol.fi[1], sol.fi[2]].to(torch.complex128)          # (3, nf)
    ph = torch.exp(1j * (x.double() @ sol.fk.double().T))                      # (M, nf)
    out = []
    for i in range(3):
        for j in range(3):
            coef = 1j * sol.fk[:, j].double() * lo[i] * sol.fw.double()
            # half-spectrum sum: modes with kz > 0 count twice (real part), kz = 0 plane is stored in full
            out.append((ph * coef[None, :]).real.sum(1))
    return sol.A * torch.stack(out, 1)

def record(sol, uh, tr, eta):
    """All columns of COLS at the tracer positions, float32 (M, len(COLS))."""
    cols = {}; sol.A = sol.force_coeff(uh)
    for name, F in field_list(sol, uh, eta):
        cols[name] = tr.interp([F])[:, 0].float(); del F
    fg = force_gradient(sol, uh, tr.x).float()
    k = 0
    for i in range(3):
        for j in range(3): cols["FG%d%d" % (i, j)] = fg[:, k]; k += 1
    return torch.stack([cols[c] for c in COLS], 1)

def eulerian_sample(sol, uh, n, seed=0):
    """G (n,3,3) and H (n,3,3) at n random grid points (float64, CPU)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, sol.N ** 3, (n,), generator=g).to(sol.dev)
    G = torch.empty((n, 3, 3), dtype=torch.float64); H = torch.empty((n, 3, 3), dtype=torch.float64)
    for i in range(3):
        for j in range(3): G[:, i, j] = sol.to_phys(1j * sol.k[j] * uh[i]).reshape(-1)[idx].double().cpu()
    ph = pressure_hat(sol, uh)
    for (i, j) in PAIR:
        v = sol.to_phys(-sol.k[i] * sol.k[j] * ph).reshape(-1)[idx].double().cpu(); H[:, i, j] = v; H[:, j, i] = v
    return G.numpy(), H.numpy()

def cell_field(sol, uh, eps):
    """int8 field of the (Z, r) cell index (7 x 6 cells of the paper) at every grid point."""
    w2 = None; g2 = None
    for c in range(3):
        w = sol.to_phys(sol.curl_c(uh, c)); w2 = w * w if w2 is None else w2.add_(w * w); del w
    for i in range(3):
        for j in range(3):
            a = sol.to_phys(1j * sol.k[j] * uh[i]); g2 = a * a if g2 is None else g2.add_(a * a); del a
    KSM = eps / (4 * sol.nu)
    g2.sub_(w2, alpha=0.5).mul_(0.5 / KSM)                       # K = K_S / <K_S>
    w2.mul_(0.25 / KSM)                                          # Z
    g2.div_(torch.clamp(w2, min=1e-30))                          # r = K / Z
    ze = torch.tensor([0, .5, 1, 2, 4, 8, 16], dtype=w2.dtype, device=w2.device); re = torch.tensor([0, .25, .5, 1, 2, 4], dtype=w2.dtype, device=w2.device)
    out = torch.empty(w2.shape, dtype=torch.int8, device=w2.device); n = w2.shape[0]
    for a in range(0, n, 16):                                    # slabs: bucketize returns int64
        out[a:a + 16] = ((torch.bucketize(w2[a:a + 16], ze, right=True) - 1) * 6 + (torch.bucketize(g2[a:a + 16], re, right=True) - 1)).to(torch.int8)
    return out
