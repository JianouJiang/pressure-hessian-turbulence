#!/usr/bin/env python3
"""Continuation driver: further windows of tracer records from the saved end state of an earlier run.

  run8.py produce <out> --N 768 --seed 11 --state <state_ck.pt of the earlier run> --gate <its gate_physics.json>
                        --first 20 --target 40

Solver, tracers, forcing, time step, two-pass selection (six million seeds advanced five Kolmogorov times with trilinear
interpolation, groups taken from the grid point nearest each seed, the window then run again from the same seeds with six-point
interpolation) and the spacing of the windows are those of run.py.  Differences:
  * groups: the four of the earlier runs (cells 18-21: 2 <= Z < 4, r in [0,1/4), [1/4,1/2), [1/2,1), [1,2)) and, new, the cells
    with r < 1 at 4 <= Z < 8 (24-26), 8 <= Z < 16 (30-32) and Z >= 16 (36-38), and the controls with 1 <= r < 2 at 4 <= Z < 8 (27)
    and 8 <= Z < 16 (33); plus tracers at random (label -1);
  * only the samples from PRE before to POST after the selection time are stored (the earlier runs stored 50 before, 50 after),
    with the 57 columns that the test of section 6 uses;
  * once, at the selection time, the auxiliary columns of diag8.AUX."""
import sys, os, json, math, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hit import Solver, Tracers
import diag, diag8, frame_np
T0 = time.time(); EPS = 0.103
CELLS = (18, 19, 20, 21, 24, 25, 26, 27, 30, 31, 32, 33, 36, 37, 38)
JD = lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))

def params(N):
    kmax = N / 3.0; eta = 2.0 / kmax; nu = (eta ** 4 * EPS) ** (1.0 / 3.0)
    return dict(N=N, kmax=kmax, eta=eta, nu=nu, tau=math.sqrt(nu / EPS), eps=EPS)

def log(out, **kw):
    kw["wall_s"] = round(time.time() - T0, 1)
    with open(os.path.join(out, "log.jsonl"), "a") as f: f.write(json.dumps(kw, default=JD) + "\n")
    print(json.dumps(kw, default=JD), flush=True)

def advance(sol, uh, T, out, tag, cfl=0.6, every=200):
    """As run.advance: advance by T time units with a time step refreshed every 50 steps."""
    t_end = sol.t + T; n = 0; dt = sol.cfl_dt(uh, cfl) if T > 0 else 0.0
    while sol.t < t_end - 1e-12:
        if n % 50 == 0: dt = sol.cfl_dt(uh, cfl)
        h = min(dt, t_end - sol.t); sol.step(uh, h); n += 1
        if n % every == 0:
            e, d = sol.energy(uh), sol.dissipation(uh)
            if not math.isfinite(e): raise RuntimeError("non-finite energy")
            log(out, ev="adv", tag=tag, t=round(sol.t, 4), dt=h, E=e, eps=d, A=sol.A)

def window8(sol, uh, P, w, m1, msel, half, pre, post, seed_off):
    """One two-pass window. half: samples (of 0.1 tau) from the start of the window to the selection time; stored samples: pre
    before to post after it.  Returns (uh at the last stored sample, dict of arrays)."""
    tau, eta = P["tau"], P["eta"]; nsub = math.ceil(0.1 * tau / sol.cfl_dt(uh, 0.6)); dt = 0.1 * tau / nsub
    uh0 = uh.clone(); t0 = sol.t; g = torch.Generator(device="cpu").manual_seed(1000 + w + seed_off)
    x0 = (torch.rand((m1, 3), generator=g, dtype=torch.float64) * 2 * math.pi).to(sol.dev)
    tr = Tracers(x0.clone(), sol.N, 2, chunk=2_000_000)
    for _ in range(half * nsub): sol.step(uh, dt, tr)
    cf = diag.cell_field(sol, uh, EPS); ii = torch.remainder(torch.round(tr.x / sol.dx).long(), sol.N)
    cell = cf[ii[:, 0], ii[:, 1], ii[:, 2]].cpu(); del cf, tr, ii
    cellcount = np.bincount(cell.numpy().astype(np.int64), minlength=42)
    sel = []; lab = []
    for c in CELLS:
        idx = torch.nonzero(cell == c)[:, 0]
        if len(idx) > msel: idx = idx[torch.randperm(len(idx), generator=g)[:msel]]
        sel.append(idx); lab.append(torch.full((len(idx),), c, dtype=torch.int16))
    idx = torch.randperm(m1, generator=g)[:msel]; sel.append(idx); lab.append(torch.full((len(idx),), -1, dtype=torch.int16))
    sel = torch.cat(sel); lab = torch.cat(lab); xs = x0[sel.to(sol.dev)].clone(); del x0
    uh.copy_(uh0); del uh0; sol.t = t0
    tr = Tracers(xs, sol.N, 6); M = len(sel); L = pre + post + 1
    rec = np.empty((L, M, len(diag8.COLS8)), np.float32); ts = np.empty((L, 4)); aux = None; pos0 = None
    for _ in range((half - pre) * nsub): sol.step(uh, dt, tr)
    for s in range(L):
        if s:
            for _ in range(nsub): sol.step(uh, dt, tr)
        rec[s] = diag8.record8(sol, uh, tr, eta).cpu().numpy(); ts[s] = (sol.t, sol.energy(uh), sol.dissipation(uh), sol.A)
        if s == pre:
            aux = diag8.aux0(sol, uh, tr, eta).cpu().numpy(); pos0 = tr.x.float().cpu().numpy()
    G, H = diag.eulerian_sample(sol, uh, 1_000_000 if sol.N >= 256 else 20000, seed=5000 + w + seed_off); cs = frame_np.cell_sums(G, H, P["nu"], EPS)
    return uh, dict(rec=rec, aux=aux, pos0=pos0, label=lab.numpy(), cellcount=cellcount, m1=m1, ts=ts, dt=dt, nsub=nsub, t0=t0, pre=pre, post=post, half=half,
                    eul={k: v for k, v in cs.items()})

def save_window(out, w, d):
    p = os.path.join(out, "windows"); os.makedirs(p, exist_ok=True); tmp = os.path.join(p, "w%03d" % w)
    np.save(tmp + "_rec.part.npy", d["rec"]); os.replace(tmp + "_rec.part.npy", tmp + "_rec.npy")
    np.savez(tmp + "_meta.part.npz", aux=d["aux"], pos0=d["pos0"], label=d["label"], cellcount=d["cellcount"], m1=d["m1"], ts=d["ts"], dt=d["dt"], nsub=d["nsub"], t0=d["t0"],
             pre=d["pre"], post=d["post"], half=d["half"], cols=np.array(diag8.COLS8), aux_cols=np.array(diag8.AUX), ladder=np.array(diag8.LADDER), len_r=np.array(diag8.LEN_R),
             cells=np.array(CELLS), **{"eul_" + k: v for k, v in d["eul"].items()})
    os.replace(tmp + "_meta.part.npz", tmp + "_meta.npz")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("out"); ap.add_argument("--N", type=int, default=768)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--m1", type=int, default=6_000_000); ap.add_argument("--msel", type=int, default=25000)
    ap.add_argument("--half", type=int, default=50); ap.add_argument("--pre", type=int, default=2); ap.add_argument("--post", type=int, default=32)
    ap.add_argument("--first", type=int, default=20); ap.add_argument("--target", type=int, default=40); ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--spacing", type=float, default=2.0); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--state", required=True); ap.add_argument("--gate", default="")
    a = ap.parse_args(); assert a.mode == "produce"; os.makedirs(a.out, exist_ok=True); dev = a.device; P = params(a.N); seed_off = 100000 * (a.seed - 1)
    log(a.out, ev="start", mode=a.mode, seed=a.seed, params=P, torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if dev != "cpu" else "cpu"), args=vars(a))
    prog_f = os.path.join(a.out, "progress.json"); prog = json.load(open(prog_f)) if os.path.exists(prog_f) else dict(done=a.first)
    if prog["done"] >= a.target: log(a.out, ev="target reached"); return
    sol = Solver(P["N"], P["nu"], EPS, torch.float32, dev); ck = os.path.join(a.out, "state_ck.pt")
    st = torch.load(ck if os.path.exists(ck) else a.state, map_location=dev); uh = st["uh"]; sol.t = st["t"]; del st
    assert uh.shape[1] == a.N, (uh.shape, a.N)
    spacing = max(a.spacing, json.load(open(a.gate))["T_L"]) if a.gate and os.path.exists(a.gate) else a.spacing
    log(a.out, ev="spacing", spacing=spacing, t=sol.t, E=sol.energy(uh), eps_ratio=sol.dissipation(uh) / EPS)
    last = None
    while prog["done"] < a.target:
        tw0 = time.time(); w = prog["done"]
        if last is not None and (time.time() - T0) + 1.3 * last > a.hours * 3600: log(a.out, ev="wall limit", done=w); break
        advance(sol, uh, max(spacing - 0.1 * P["tau"] * (a.half + a.post), 0.0), a.out, "gap%03d" % w)
        uh, d = window8(sol, uh, P, w, a.m1, a.msel, a.half, a.pre, a.post, seed_off); save_window(a.out, w, d)
        for c in range(3): uh[c] = sol.to_spec(sol.to_phys(uh[c]))          # remove any non-Hermitian round-off
        sol.project(uh)
        tmp = ck + ".part"; torch.save(dict(uh=uh, t=sol.t), tmp); os.replace(tmp, ck)
        prog["done"] = w + 1; json.dump(prog, open(prog_f, "w")); last = time.time() - tw0
        lab = d["label"]; log(a.out, ev="window", w=w, seconds=last, tracers=int(d["rec"].shape[1]), selected={str(c): int((lab == c).sum()) for c in CELLS + (-1,)},
                              eps_ratio=float(d["ts"][:, 2].mean() / EPS), peak_GiB=(torch.cuda.max_memory_allocated() / 2 ** 30 if dev != "cpu" else 0))
    log(a.out, ev="exit", done=prog["done"])

if __name__ == "__main__": main()
