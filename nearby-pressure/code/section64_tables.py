#!/usr/bin/env python3
"""Tables of the test at stronger vorticity, from data/section64_test.json.
  section64_tables.py [folder]     writes section64_ranges.csv and section64_groups.csv (default: data/)"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); H = "3.25"
BINS = [("2-4", ("c18", "c19", "c20")), ("4-8", ("c24", "c25", "c26")), ("8-16", ("c30", "c31", "c32"))]
MORE = [(">=16", ("c36", "c37", "c38"))]; CONTROL = [("2-4", "c21"), ("4-8", "c27"), ("8-16", "c33")]; R3 = ("0-1/4", "1/4-1/2", "1/2-1")

def rows(R):
    limit = R["rules"]["local"]["residual25"]; span = lambda x, p: ["%.*f" % (p, min(x)), "%.*f" % (p, max(x))]
    kol = lambda g: R[g]["fix"]; loc = lambda g: R[g]["local_time"]; three = lambda s, j: ["%.3f" % s[k][j] for k in range(3)]
    A = [["Z", "share_within_4eta_min", "max", "share_16_40eta_min", "max", "peak_time_tau_eta_min", "max", "share_within_4eta_local_min", "max", "share_16_40eta_local_min", "max", "peak_time_local_min", "max"]]
    for z, G in BINS:
        V = [g for g in G if R[g]["residual25"] < limit]          # the equation of v must close over 2.5 Kolmogorov times for the columns in units of 1/omega(0)
        A.append([z] + span([kol(g)["share"][0][0] for g in G], 2) + span([kol(g)["share"][0][3] for g in G], 2) + span([kol(g)["peak_t"][0] for g in G], 2)
                 + span([loc(g)["share"][H][0][0] for g in V], 2) + span([loc(g)["share"][H][0][3] for g in V], 2) + span([loc(g)["peak_s"][0] for g in V], 1))
    ci = lambda n: [n, n + "_lo", n + "_hi"]
    B = [["group", "Z", "r", "tracers", "residual", "residual_2.5tau", "coefficient_ratio_within_8eta"] + ci("share_within_4eta") + ["share_4_8eta", "share_8_16eta", "share_16_40eta"] + ci("growth") + ci("peak_time_tau_eta")
          + ci("peak_time_local") + ci("share_within_4eta_local") + ["share_4_8eta_local", "share_16_40eta_local"]]
    for g, z, r in [(g, z, r) for z, G in BINS + MORE for g, r in zip(G, R3)] + [(g, z, "1-2 (control)") for z, g in CONTROL]:
        s, q = kol(g)["share"], loc(g)["share"][H]; f3 = lambda t: ["%.3f" % x for x in t[:3]]
        B.append([g, z, r, "%d" % R["tracers"][g], "%.3f" % R[g]["residual"], "%.3f" % R[g]["residual25"], "%.2f" % kol(g)["near8"]["c_noV"][0]] + three(s, 0) + ["%.3f" % s[0][j] for j in (1, 2, 3)]
                 + f3(kol(g)["growth"]) + f3(kol(g)["peak_t"]) + f3(loc(g)["peak_s"]) + three(q, 0) + ["%.3f" % q[0][1], "%.3f" % q[0][3]])
    return A, B

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else DATA; A, B = rows(json.load(open(os.path.join(DATA, "section64_test.json"))))
    for n, T in (("section64_ranges", A), ("section64_groups", B)): csv.writer(open(os.path.join(out, n + ".csv"), "w", newline=""), lineterminator="\n").writerows(T)
