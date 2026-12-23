#!/usr/bin/env python3
"""Offline check of the released results (NumPy and SciPy, about a minute).
1. Repeats the test of section 6 from the 20 released window files and compares every number with data/section6_test.json.
2. Rebuilds the tables of the test at stronger vorticity from data/section64_test.json and compares them with the released CSV files.
3. Re-evaluates the predicted bounds of that test from the stored intervals and compares them with the stored outcomes."""
import contextlib, io, json, os, sys, tempfile
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); sys.path[:0] = [HERE, os.path.join(HERE, "analysis")]
import n10_score, section64_tables
load = lambda n: json.load(open(os.path.join(DATA, n)))
def differ(a, b, p=""):
    if isinstance(b, dict): return [p + "/" + str(k) for k in b if k not in a] + [x for k in b if k in a for x in differ(a[k], b[k], p + "/" + str(k))]
    if isinstance(b, (list, tuple)): return [p + " length"] if len(a) != len(b) else [x for i, (u, v) in enumerate(zip(a, b)) for x in differ(u, v, "%s[%d]" % (p, i))]
    if isinstance(b, bool) or isinstance(b, str): return [] if a == b else [p]
    return [] if abs(float(a) - float(b)) <= 1e-8 * max(1.0, abs(float(b))) else ["%s: %r, released %r" % (p, a, b)]
bad = 0
with tempfile.TemporaryDirectory() as t:
    out = os.path.join(t, "section6.json"); log = io.StringIO()
    with contextlib.redirect_stdout(log): n10_score.main(os.path.join(DATA, "section6_windows"), out, os.path.join(DATA, "section6_closure.json"))
    new, old = json.load(open(out)), load("section6_test.json"); d = differ(new, old); bad += len(d); print("section 6: %s; bounds held %d of %d" % ("all released numbers reproduced" if not d else "%d differences, e.g. %s" % (len(d), d[0]), sum(new["conditions"].values()), len(new["conditions"])))
    section64_tables_out = section64_tables.rows(load("section64_test.json"))
    for n, T in zip(("section64_ranges.csv", "section64_groups.csv"), section64_tables_out):
        same = open(os.path.join(DATA, n)).read() == "\n".join(",".join(r) for r in T) + "\n"; bad += not same; print("%s: %s" % (n, "rebuilt, identical" if same else "DIFFERS"))
R = load("section64_test.json"); b = R["rules"]["kolmogorov"]; held = 0; n = 0
for g in b["groups"]:
    f = R[g]["fix"]; s, lo, hi = f["share"]; q = [f["near8"]["c_noV"][1] >= b["c_noV"], lo[0] >= b["share_in4"], hi[3] <= b["share_16_40"], s[0] >= b["x_4_8"] * s[1], s[0] >= b["x_8_16"] * s[2], f["growth"][1] >= b["growth"]]; held += sum(q); n += len(q)
c = R["rules"]["local"]; h2 = n2 = 0
for g in c["groups"]:
    if R[g]["residual25"] >= c["residual25"]: continue
    q = R[g]["local_time"]; s, lo, hi = q["share"][str(float(c["S"]))]; v = [q["peak_s"][1] >= c["peak_lo"] and q["peak_s"][2] <= c["peak_hi"], lo[0] >= c["share_in4"], hi[3] <= c["share_16_40"], s[0] >= c["x_4_8"] * s[1]]; h2 += sum(v); n2 += len(v)
e = R["rules"]["timing"]; t = [R["exponent"][k]["a"][1] > e["a_lo"] and R["exponent"][k]["a"][2] < e["a_hi"] for k in e["ranges"]]; p = R["halves"]["pooled_" + e["pooled"]]; t.append(p["a_within"][1] > 0 and p["a_within_local"][1] > 0)
ok = (held, n) == (sum(R["bounds_A"].values()), len(R["bounds_A"])) and (h2, n2) == (sum(R["bounds_C"].values()), len(R["bounds_C"])) and t == list(R["bounds_B"].values()); bad += not ok
print("section 6.4: bounds in Kolmogorov times held %d of %d; timing %d of %d; in units of 1/omega(0) %d of %d: %s" % (held, n, sum(t), len(t), h2, n2, "as stored" if ok else "NOT as stored"))
print("RESULT:", "PASS" if not bad else "FAIL"); sys.exit(bool(bad))
