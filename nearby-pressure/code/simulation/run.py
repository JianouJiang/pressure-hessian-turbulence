#!/usr/bin/env python3
"""Driver of the simulations at R_lambda 173 (--N 768), 119 (--N 512 --seed 12) and 182 (--N 768 --seed 11).
  validate <out> --N 512 : unit tests, spin-up, physics checks, interpolation, time-step and precision checks, memory test of the
                           production size; writes <out>/gates.json; exit 0 only if every required check passes.
  produce  <out> --N 768 : spin-up, physics check, then windows of tracer records until the target or the wall limit."""
import sys, os, json, math, time, argparse, subprocess, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hit import Solver, Tracers, random_state, pad_state
import diag, frame_np
T0 = time.time(); EPS = 0.103; PRIMARY = (18, 19, 20, 21); SEED_OFF = 0
JD = lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))

def params(N):
    kmax = N / 3.0; eta = 2.0 / kmax; nu = (eta ** 4 * EPS) ** (1.0 / 3.0)
    return dict(N=N, kmax=kmax, eta=eta, nu=nu, tau=math.sqrt(nu / EPS), eps=EPS)

def log(out, **kw):
    kw["wall_s"] = round(time.time() - T0, 1)
    with open(os.path.join(out, "log.jsonl"), "a") as f: f.write(json.dumps(kw, default=JD) + "\n")
    print(json.dumps(kw, default=JD), flush=True)

def advance(sol, uh, T, out, tag, cfl=0.6, every=200):
    """Advance by T time units with a time step refreshed every 50 steps; returns the time-mean dissipation."""
    t_end = sol.t + T; n = 0; acc = []; dt = sol.cfl_dt(uh, cfl)
    while sol.t < t_end - 1e-12:
        if n % 50 == 0: dt = sol.cfl_dt(uh, cfl)
        h = min(dt, t_end - sol.t); sol.step(uh, h); n += 1
        if n % every == 0:
            e, d = sol.energy(uh), sol.dissipation(uh); acc.append(d)
            if not math.isfinite(e): raise RuntimeError("non-finite energy")
            log(out, ev="adv", tag=tag, t=round(sol.t, 4), dt=h, E=e, eps=d, A=sol.A)
    return float(np.mean(acc)) if acc else sol.dissipation(uh)

def spinup(P, out, dev, dtype, t_coarse, t_fine, seed=1):
    f = os.path.join(out, "state_spinup.pt")
    sol = Solver(P["N"], P["nu"], EPS, dtype, dev)
    if os.path.exists(f):
        st = torch.load(f, map_location=dev); sol.t = st["t"]; return sol, st["uh"], st["eps_mean"]
    N0 = P["N"] // 2; s0 = Solver(N0, P["nu"], EPS, dtype, dev); uh = random_state(s0, 0.7, 2.5, seed)
    advance(s0, uh, t_coarse, out, "spin%d" % N0); uh = pad_state(uh, P["N"]); del s0
    if dev != "cpu": torch.cuda.empty_cache()
    sol.t = t_coarse; advance(sol, uh, t_fine - 1.0, out, "spin%d" % P["N"])
    for extra in range(7):                               # up to six more time units until dissipation is within 8 % of the injection
        e0 = sol.energy(uh); em = advance(sol, uh, 1.0, out, "spin%d_last" % P["N"], every=20); dEdt = sol.energy(uh) - e0
        log(out, ev="spin_check", extra=extra, eps_ratio=em / EPS, dEdt=dEdt, balance=(dEdt + em - EPS) / EPS)
        if abs(em / EPS - 1) < 0.08: break
    torch.save(dict(uh=uh, t=sol.t, eps_mean=em, dEdt=dEdt), f)
    return sol, uh, em

def physics(sol, uh, P, out, eps_mean, nsnap=3, npts=2_000_000, gap=0.5):
    tot = None
    for s in range(nsnap):
        if s: advance(sol, uh, gap, out, "phys")
        G, H = diag.eulerian_sample(sol, uh, npts, seed=100 + s); cs = frame_np.cell_sums(G, H, P["nu"], EPS)
        g11 = np.concatenate([G[:, i, i] for i in range(3)])
        cs["g2"] = np.array([np.mean(g11 ** 2)]); cs["g3"] = np.array([np.mean(g11 ** 3)]); cs["g4"] = np.array([np.mean(g11 ** 4)])
        tot = cs if tot is None else {k: tot[k] + cs[k] for k in cs}
    E = sol.energy(uh); up = math.sqrt(2 * E / 3); sp = sol.spectrum(uh).cpu().numpy(); k = np.arange(len(sp))
    L = math.pi / (2 * up * up) * float((sp[1:] / k[1:]).sum()); lam = math.sqrt(15 * P["nu"] * up * up / eps_mean)
    y = tot["y"].sum(); g2, g3, g4 = tot["g2"][0] / nsnap, tot["g3"][0] / nsnap, tot["g4"][0] / nsnap
    e0 = sol.energy(uh); t0 = sol.t; em2 = advance(sol, uh, 0.5, out, "phys_balance", every=10); dEdt = (sol.energy(uh) - e0) / (sol.t - t0)
    r = dict(E=E, uprime=up, eps_mean=eps_mean, eps_ratio=eps_mean / EPS, balance=(dEdt + em2 - EPS) / EPS, dEdt=dEdt, spectrum=sp.tolist(),
             L=L, T_L=L / up, R_lambda=up * lam / P["nu"],
             kmax_eta=P["kmax"] * (P["nu"] ** 3 / eps_mean) ** 0.25, skew=g3 / g2 ** 1.5, flat=g4 / g2 ** 2,
             A=tot["A"].sum() / y, I=tot["I"].sum() / y, T=tot["T"].sum() / y, Bp=tot["Bp"].sum() / y,
             T_groups=[tot["T"][c] / tot["y"][c] for c in PRIMARY], I_groups=[tot["I"][c] / tot["y"][c] for c in PRIMARY],
             n_groups=[int(tot["n"][c]) for c in PRIMARY], Tpos_groups=[tot["Tpos"][c] / max(tot["n"][c], 1) for c in PRIMARY])
    chk = dict(eps=abs(r["eps_ratio"] - 1) < 0.15, balance=abs(r["balance"]) < 0.03, skew=-0.62 < r["skew"] < -0.42, kmax_eta=r["kmax_eta"] > 1.8, SH=abs(r["Bp"]) < 0.10,
               A=-0.10 < r["A"] < 0.30, I=-1.20 < r["I"] < -0.60, T=0.55 < r["T"] < 1.10,
               groups=all(0.25 < v < 0.75 for v in r["T_groups"][:3]), counts=min(r["n_groups"][:3]) >= 5000)
    r["checks"] = chk; r["pass"] = all(chk.values()); return r

def interp_gate(sol, uh):
    N = sol.N; g = torch.Generator(device="cpu").manual_seed(7); n = 200000
    idx = torch.randint(0, N, (n, 3), generator=g).to(sol.dev); sh = torch.tensor([0.37, 0.61, 0.83], dtype=torch.float64, device=sol.dev) * sol.dx
    x = idx.double() * sol.dx + sh; tr = Tracers(x, N, 6); ph = diag.pressure_hat(sol, uh)
    phase = torch.exp(1j * (sol.k[0] * float(sh[0]) + sol.k[1] * float(sh[1]) + sol.k[2] * float(sh[2]))); out = {}
    for name, fh in (("G00", 1j * sol.k[0] * uh[0]), ("G01", 1j * sol.k[1] * uh[0]), ("H00", -sol.k[0] * sol.k[0] * ph), ("H01", -sol.k[0] * sol.k[1] * ph)):
        a = tr.interp([sol.to_phys(fh)])[:, 0]; b = sol.to_phys(fh * phase)[idx[:, 0], idx[:, 1], idx[:, 2]]
        out[name] = float(torch.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))
    out["pass"] = out["G00"] < 0.01 and out["G01"] < 0.01 and out["H00"] < 0.02 and out["H01"] < 0.02
    return out

def tracer_run(sol, uh, x0, dt, nsteps):
    u = uh.clone(); s = Solver(sol.N, sol.nu, sol.eps, sol.rd, sol.dev) if False else sol; t0 = sol.t; tr = Tracers(x0.clone(), sol.N, 6)
    for _ in range(nsteps): sol.step(u, dt, tr)
    g = tr.interp([sol.to_phys(1j * sol.k[0] * u[0]), sol.to_phys(1j * sol.k[1] * u[0])]).double().cpu(); sol.t = t0
    return tr.x.cpu(), g, sol.energy(u)

def wrapdiff(a, b): return torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi

def dt_gate(sol, uh, P):
    g = torch.Generator(device="cpu").manual_seed(11); x0 = (torch.rand((20000, 3), generator=g, dtype=torch.float64) * 2 * math.pi).to(sol.dev)
    nsub = math.ceil(0.1 * P["tau"] / sol.cfl_dt(uh, 0.6)); dt = 0.1 * P["tau"] / nsub
    xa, ga, _ = tracer_run(sol, uh, x0, dt, 50 * nsub); xb, gb, _ = tracer_run(sol, uh, x0, dt / 2, 100 * nsub)
    r = dict(dt=dt, nsub=nsub, pos_rms_eta=float(torch.sqrt((wrapdiff(xa, xb) ** 2).sum(1).mean())) / P["eta"],
             G_rel=float(torch.sqrt(((ga - gb) ** 2).mean() / (gb ** 2).mean())))
    r["pass"] = r["pos_rms_eta"] < 0.1 and r["G_rel"] < 0.05; return r

def precision_gate(sol, uh, P):
    g = torch.Generator(device="cpu").manual_seed(13); x0 = (torch.rand((20000, 3), generator=g, dtype=torch.float64) * 2 * math.pi).to(sol.dev)
    nsub = math.ceil(0.1 * P["tau"] / sol.cfl_dt(uh, 0.6)); dt = 0.1 * P["tau"] / nsub
    xa, ga, ea = tracer_run(sol, uh, x0, dt, 10 * nsub)
    s64 = Solver(sol.N, sol.nu, sol.eps, torch.float64, sol.dev); t0 = time.time()
    xb, gb, eb = tracer_run(s64, uh.to(torch.complex128), x0, dt, 10 * nsub)
    r = dict(pos_rms_eta=float(torch.sqrt((wrapdiff(xa, xb) ** 2).sum(1).mean())) / P["eta"], G_rel=float(torch.sqrt(((ga - gb) ** 2).mean() / (gb ** 2).mean())),
             E_rel=abs(ea / eb - 1), s_per_step_fp64=(time.time() - t0) / (10 * nsub))
    r["pass"] = r["pos_rms_eta"] < 0.01 and r["G_rel"] < 0.01 and r["E_rel"] < 1e-4; return r

def window(sol, uh, P, w, m1, msel, nsamp, half):
    """One two-pass window: returns (uh at the end, dict of arrays). half = samples before the conditioning time."""
    tau, eta = P["tau"], P["eta"]; nsub = math.ceil(0.1 * tau / sol.cfl_dt(uh, 0.6)); dt = 0.1 * tau / nsub
    uh0 = uh.clone(); t0 = sol.t; g = torch.Generator(device="cpu").manual_seed(1000 + w + SEED_OFF)
    x0 = (torch.rand((m1, 3), generator=g, dtype=torch.float64) * 2 * math.pi).to(sol.dev)
    tr = Tracers(x0.clone(), sol.N, 2, chunk=2_000_000)
    for _ in range(half * nsub): sol.step(uh, dt, tr)
    cf = diag.cell_field(sol, uh, EPS); ii = torch.remainder(torch.round(tr.x / sol.dx).long(), sol.N)
    cell = cf[ii[:, 0], ii[:, 1], ii[:, 2]].cpu(); del cf, tr, ii
    cellcount = np.bincount(cell.numpy().astype(np.int64), minlength=42)
    sel = []; lab = []
    for c in PRIMARY:
        idx = torch.nonzero(cell == c)[:, 0]
        if len(idx) > msel: idx = idx[torch.randperm(len(idx), generator=g)[:msel]]
        sel.append(idx); lab.append(torch.full((len(idx),), c, dtype=torch.int16))
    idx = torch.randperm(m1, generator=g)[:msel]; sel.append(idx); lab.append(torch.full((len(idx),), -1, dtype=torch.int16))
    sel = torch.cat(sel); lab = torch.cat(lab); xs = x0[sel.to(sol.dev)].clone(); del x0
    uh.copy_(uh0); del uh0; sol.t = t0
    tr = Tracers(xs, sol.N, 6); M = len(sel); rec = np.empty((nsamp + 1, M, len(diag.COLS)), np.float32); pos = np.empty((nsamp + 1, M, 3), np.float32)
    ts = np.empty((nsamp + 1, 4))
    for s in range(nsamp + 1):
        if s:
            for _ in range(nsub): sol.step(uh, dt, tr)
        rec[s] = diag.record(sol, uh, tr, eta).cpu().numpy(); pos[s] = tr.x.float().cpu().numpy()
        ts[s] = (sol.t, sol.energy(uh), sol.dissipation(uh), sol.A)
    G, H = diag.eulerian_sample(sol, uh, 1_000_000, seed=5000 + w + SEED_OFF); cs = frame_np.cell_sums(G, H, P["nu"], EPS)
    return uh, dict(rec=rec, pos=pos, label=lab.numpy(), cellcount=cellcount, m1=m1, ts=ts, dt=dt, nsub=nsub, t0=t0, eul={k: v for k, v in cs.items()})

def save_window(out, w, d):
    p = os.path.join(out, "windows"); os.makedirs(p, exist_ok=True); tmp = os.path.join(p, "w%03d" % w)
    np.save(tmp + "_rec.part.npy", d["rec"]); os.replace(tmp + "_rec.part.npy", tmp + "_rec.npy")
    np.savez(tmp + "_meta.part.npz", pos=d["pos"], label=d["label"], cellcount=d["cellcount"], m1=d["m1"], ts=d["ts"], dt=d["dt"], nsub=d["nsub"], t0=d["t0"], cols=np.array(diag.COLS), **{"eul_" + k: v for k, v in d["eul"].items()})
    os.replace(tmp + "_meta.part.npz", tmp + "_meta.npz")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("out"); ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--prodN", type=int, default=768); ap.add_argument("--device", default="cuda"); ap.add_argument("--tc", type=float, default=16.0)
    ap.add_argument("--tf", type=float, default=4.0); ap.add_argument("--m1", type=int, default=6_000_000); ap.add_argument("--msel", type=int, default=25000)
    ap.add_argument("--nsamp", type=int, default=100); ap.add_argument("--target", type=int, default=20); ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--spacing", type=float, default=2.0); ap.add_argument("--small", action="store_true"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = a.device; P = params(a.N)
    global SEED_OFF; SEED_OFF = 100000 * (a.seed - 1)
    log(a.out, ev="start", mode=a.mode, seed=a.seed, params=P, torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if dev != "cpu" else "cpu"))
    if a.mode == "validate":
        gates = {}
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests.py"), dev], capture_output=True, text=True)
        gates["unit"] = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else dict(**{"pass": False, "err": r.stderr[-500:]})
        log(a.out, ev="gate", name="unit", r=gates["unit"])
        sol, uh, em = spinup(P, a.out, dev, torch.float32, a.tc, a.tf)
        gates["physics"] = physics(sol, uh, P, a.out, em, npts=(200000 if a.small else 2_000_000)); log(a.out, ev="gate", name="physics", r=gates["physics"])
        gates["interp"] = interp_gate(sol, uh); log(a.out, ev="gate", name="interp", r=gates["interp"])
        gates["dt"] = dt_gate(sol, uh, P); log(a.out, ev="gate", name="dt", r=gates["dt"])
        gates["precision"] = precision_gate(sol, uh, P); log(a.out, ev="gate", name="precision", r=gates["precision"])
        del sol, uh
        if dev != "cpu":
            torch.backends.cuda.cufft_plan_cache.clear(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        P2 = params(a.prodN); s2 = Solver(a.prodN, P2["nu"], EPS, torch.float32, dev); u2 = random_state(s2, 0.7, 2.5, 2); t0 = time.time()
        for _ in range(5): s2.step(u2, 1e-4)
        sps = (time.time() - t0) / 5; t0 = time.time()
        u2, d = window(s2, u2, P2, 0, a.m1, a.msel, 1, 1); tw = time.time() - t0
        peak = torch.cuda.max_memory_reserved() / 2 ** 30 if dev != "cpu" else 0.0; total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if dev != "cpu" else 1e9
        gates["memory"] = dict(N=a.prodN, peak_GiB=peak, total_GiB=total, s_per_step=sps, short_window_s=tw, nsub=int(d["nsub"]), tracers=int(d["rec"].shape[1]), free_GiB=(torch.cuda.mem_get_info()[0] / 2 ** 30 if dev != "cpu" else 0.0), **{"pass": peak < 0.88 * total})
        log(a.out, ev="gate", name="memory", r=gates["memory"])
        ok = all(g["pass"] for g in gates.values()); gates["pass"] = bool(ok)
        json.dump(gates, open(os.path.join(a.out, "gates.json"), "w"), indent=1, default=JD); sys.exit(0 if ok else 3)
    if a.mode == "produce":
        prog_f = os.path.join(a.out, "progress.json"); prog = json.load(open(prog_f)) if os.path.exists(prog_f) else dict(done=0)
        if prog["done"] >= a.target: log(a.out, ev="target reached"); return
        sol = Solver(P["N"], P["nu"], EPS, torch.float32, dev); ck = os.path.join(a.out, "state_ck.pt")
        if os.path.exists(ck) and prog["done"] > 0:
            st = torch.load(ck, map_location=dev); uh = st["uh"]; sol.t = st["t"]; del st
        else:
            sol, uh, em = spinup(P, a.out, dev, torch.float32, a.tc, a.tf, seed=a.seed)
            g2f = os.path.join(a.out, "gate_physics.json")
            if not os.path.exists(g2f):
                r = physics(sol, uh, P, a.out, em, npts=(200000 if a.small else 4_000_000)); json.dump(r, open(g2f, "w"), indent=1, default=JD); log(a.out, ev="gate", name="physics", r=r)
            if not json.load(open(g2f))["pass"]: log(a.out, ev="STOP physics gate failed"); sys.exit(3)
        g2 = os.path.join(a.out, "gate_physics.json"); spacing = max(a.spacing, json.load(open(g2))["T_L"]) if os.path.exists(g2) else a.spacing
        log(a.out, ev="spacing", spacing=spacing)
        last = None
        while prog["done"] < a.target:
            tw0 = time.time(); w = prog["done"]
            if last is not None and (time.time() - T0) + 1.3 * last > a.hours * 3600: log(a.out, ev="wall limit", done=w); break
            if w > 0: advance(sol, uh, max(spacing - 0.1 * P["tau"] * a.nsamp, 0.0), a.out, "gap%03d" % w)
            uh, d = window(sol, uh, P, w, a.m1, a.msel, a.nsamp, a.nsamp // 2); save_window(a.out, w, d)
            for c in range(3): uh[c] = sol.to_spec(sol.to_phys(uh[c]))          # remove any non-Hermitian round-off
            sol.project(uh)
            tmp = ck + ".part"; torch.save(dict(uh=uh, t=sol.t), tmp); os.replace(tmp, ck)
            prog["done"] = w + 1; json.dump(prog, open(prog_f, "w")); last = time.time() - tw0
            log(a.out, ev="window", w=w, seconds=last, tracers=int(d["rec"].shape[1]), in_group_selected=[int((d["label"] == c).sum()) for c in PRIMARY],
                peak_GiB=(torch.cuda.max_memory_allocated() / 2 ** 30 if dev != "cpu" else 0))
        log(a.out, ev="exit", done=prog["done"])

if __name__ == "__main__": main()
