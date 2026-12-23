"""Forced isotropic turbulence, Fourier pseudo-spectral, one GPU, with fluid tracers.
Rotational form u x omega, 2/3-rule truncation |k| <= N/3, low-storage third-order Runge-Kutta (Williamson) with the
viscous term integrated exactly, constant-power forcing f = A(t) u_low on |k|^2 <= KF2 with A = eps_inj / (2 E_low).
Box 2 pi.  Fourier coefficients use norm='forward'.  Arrays: u_hat[c, kx, ky, kz>=0]."""
import math, torch
RK_A = (0.0, -5.0 / 9.0, -153.0 / 128.0); RK_B = (1.0 / 3.0, 15.0 / 16.0, 8.0 / 15.0); RK_C = (1.0 / 3.0, 5.0 / 12.0, 1.0 / 4.0)
KF2 = 6
PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

class Solver:
    def __init__(s, N, nu, eps_inj, dtype=torch.float32, device="cpu"):
        s.N, s.nu, s.eps, s.rd, s.dev = N, nu, eps_inj, dtype, device
        s.cd = torch.complex64 if dtype == torch.float32 else torch.complex128
        k1 = torch.fft.fftfreq(N, 1.0 / N, dtype=dtype, device=device); kz = torch.arange(N // 2 + 1, dtype=dtype, device=device)
        s.k = (k1[:, None, None], k1[None, :, None], kz[None, None, :])
        s.k2 = s.k[0] ** 2 + s.k[1] ** 2 + s.k[2] ** 2
        s.mask = (s.k2 <= (N / 3.0) ** 2) & (s.k2 > 0)
        s.wz = torch.full((N // 2 + 1,), 2.0, dtype=dtype, device=device); s.wz[0] = 1.0     # rfft weights (Nyquist plane is masked)
        f = torch.nonzero((s.k2 <= KF2) & (s.k2 > 0)); s.fi = (f[:, 0], f[:, 1], f[:, 2])
        s.fk = torch.stack([s.k[0][f[:, 0], 0, 0], s.k[1][0, f[:, 1], 0], s.k[2][0, 0, f[:, 2]]], 1)   # (nf, 3)
        s.fw = s.wz[f[:, 2]]
        s.dx = 2 * math.pi / N; s.t = 0.0; s.A = 0.0
    # ---- transforms
    def to_phys(s, fh): return torch.fft.irfftn(fh, s=(s.N,) * 3, dim=(-3, -2, -1), norm="forward")
    def to_spec(s, f): return torch.fft.rfftn(f, dim=(-3, -2, -1), norm="forward")
    def curl_c(s, uh, c):
        a, b = (c + 1) % 3, (c + 2) % 3
        return 1j * (s.k[a] * uh[b] - s.k[b] * uh[a])
    def project(s, uh):
        div = (s.k[0] * uh[0] + s.k[1] * uh[1] + s.k[2] * uh[2]) / torch.clamp(s.k2, min=1.0)
        for c in range(3): uh[c] -= s.k[c] * div
        uh *= s.mask
    # ---- diagnostics of the state
    def energy(s, uh): return 0.5 * float(((uh.real ** 2 + uh.imag ** 2).sum(0) * s.wz).sum())
    def dissipation(s, uh): return 2 * s.nu * 0.5 * float(((uh.real ** 2 + uh.imag ** 2).sum(0) * s.k2 * s.wz).sum())
    def force_coeff(s, uh):
        lo = uh[:, s.fi[0], s.fi[1], s.fi[2]]
        return s.eps / float(((lo.real ** 2 + lo.imag ** 2).sum(0) * s.fw).sum()) if s.eps > 0 else 0.0
    def spectrum(s, uh):
        e = 0.5 * (uh.real ** 2 + uh.imag ** 2).sum(0) * s.wz
        sh = torch.round(torch.sqrt(s.k2)).long().reshape(-1)
        return torch.bincount(sh, weights=e.reshape(-1).double(), minlength=s.N)[: s.N // 2]
    # ---- one step; tracers (optional) are advanced with the stage velocities
    def step(s, uh, dt, tr=None):
        d = getattr(s, "_d", None)
        if d is None or d.shape != uh.shape: d = s._d = torch.zeros_like(uh)
        if tr is not None and tr.dx is None: tr.dx = torch.zeros_like(tr.x)
        for st in range(3):
            A = s.force_coeff(uh); s.A = A
            U = [s.to_phys(uh[c]) for c in range(3)]
            if tr is not None:
                vel = tr.velocity(U)
                tr.dx.mul_(RK_A[st]).add_(vel, alpha=dt); tr.x.add_(tr.dx, alpha=RK_B[st]); tr.x.remainder_(2 * math.pi)
            W = [s.to_phys(s.curl_c(uh, c)) for c in range(3)]
            d.mul_(RK_A[st])
            for c in range(3):
                a, b = (c + 1) % 3, (c + 2) % 3
                nl = s.to_spec(U[a] * W[b] - U[b] * W[a]); nl *= s.mask
                d[c].add_(nl, alpha=dt); del nl
            del U, W
            if A:
                d[:, s.fi[0], s.fi[1], s.fi[2]] += (dt * A) * uh[:, s.fi[0], s.fi[1], s.fi[2]]
            uh.add_(d, alpha=RK_B[st]); s.project(uh)
            fac = torch.exp(s.k2 * (-s.nu * RK_C[st] * dt)); uh *= fac; d *= fac; del fac
        s.t += dt
        return uh
    def cfl_dt(s, uh, cfl=0.6):
        m = 0.0
        U = sum(s.to_phys(uh[c]).abs() for c in range(3))
        return cfl * s.dx / float(U.max())

def lagrange6(t):
    """Weights of the six-point Lagrange interpolant at nodes -2..3 for fraction t in [0,1); t (M,) -> (M,6)."""
    nodes = torch.arange(-2, 4, dtype=t.dtype, device=t.device)
    w = []
    for j in range(6):
        num = torch.ones_like(t); den = 1.0
        for m in range(6):
            if m != j: num = num * (t - nodes[m]); den *= float(nodes[j] - nodes[m])
        w.append(num / den)
    return torch.stack(w, 1)

class Tracers:
    """Positions in double precision; interpolation order 6 (Lagrange) or 2 (trilinear)."""
    def __init__(s, x, N, order=6, chunk=250000):
        s.x = x.double(); s.N = N; s.order = order; s.dx = None; s.chunk = chunk; s.h = 2 * math.pi / N
    def _stencil(s, x):
        q = x / s.h; i0 = torch.floor(q); t = (q - i0)
        if s.order == 6:
            off = torch.arange(-2, 4, device=x.device); w = [lagrange6(t[:, c]) for c in range(3)]
        else:
            off = torch.arange(0, 2, device=x.device); w = [torch.stack([1 - t[:, c], t[:, c]], 1) for c in range(3)]
        idx = [((i0[:, c].long()[:, None] + off[None, :]) % s.N) for c in range(3)]
        return idx, w
    def interp(s, fields, x=None):
        """fields: list of real (N,N,N) tensors -> (M, len(fields)) in the fields' dtype."""
        x = s.x if x is None else x; out = []
        for a in range(0, len(x), s.chunk):
            idx, w = s._stencil(x[a:a + s.chunk]); w = [v.to(fields[0].dtype) for v in w]
            ix, iy, iz = idx[0][:, :, None, None], idx[1][:, None, :, None], idx[2][:, None, None, :]
            cols = []
            for F in fields:
                v = F[ix, iy, iz]
                cols.append(torch.einsum("mabc,ma,mb,mc->m", v, w[0], w[1], w[2]))
            out.append(torch.stack(cols, 1))
        return torch.cat(out)
    def velocity(s, U): return s.interp(U).double()

def pad_state(uh, N_new):
    """Copy the Fourier coefficients of an N^3 state to an N_new^3 grid (N_new >= N), zeros elsewhere."""
    N = uh.shape[1]; out = uh.new_zeros((3, N_new, N_new, N_new // 2 + 1)); h = N // 2
    for sx in (slice(0, h), slice(-h + 1, None)):
        for sy in (slice(0, h), slice(-h + 1, None)):
            out[:, sx, sy, :h] = uh[:, sx, sy, :h]
    return out

def random_state(sol, energy=0.7, kp=2.5, seed=1):
    """Solenoidal random-phase field with E(k) ~ k^4 exp(-2 (k/kp)^2), scaled to the given energy."""
    g = torch.Generator(device="cpu").manual_seed(seed); N = sol.N
    u = torch.randn((3, N, N, N), generator=g, dtype=sol.rd).to(sol.dev)
    uh = torch.stack([sol.to_spec(u[c]) for c in range(3)]); del u
    k = torch.sqrt(sol.k2); uh *= k * torch.exp(-(k / kp) ** 2); sol.project(uh)
    uh *= math.sqrt(energy / sol.energy(uh))
    return uh
