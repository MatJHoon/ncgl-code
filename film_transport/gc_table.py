"""G_c of every candidate film along z -> gc_table.csv.

Sites whose dwell time tau_i = 1 / sum_j k_ij exceeds T = 0.1 s are removed and the
Boltzmann occupation is renormalised over the remaining sites before percolation.

usage: python gc_table.py [molecules_40.csv] [out.csv]
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import netlib
from critical import percolation

T = 0.1


def dwell(c):
    K = np.zeros(c["N"])
    np.add.at(K, c["a"], c["kf"])
    np.add.at(K, c["b"], c["kr"])
    return np.where(K > 0, 1.0 / np.maximum(K, 1e-300), np.inf)


def gc(c, T=T, axis=2):
    bad = dwell(c) > T
    if bad.any():
        keep = ~bad; E = c["E"]
        p = np.zeros(c["N"]); p[keep] = np.exp(-(E[keep] - E[keep].min()) / netlib.KT); p /= p.sum()
        c = dict(c); G = c["kf"] * p[c["a"]]; G[bad[c["a"]] | bad[c["b"]]] = 0.0; c["G"] = G
    return percolation(c, axis)["gc"]


if __name__ == "__main__":
    mols = sys.argv[1] if len(sys.argv) > 1 else os.path.join(netlib.DATA, "7_film_transport", "tables", "molecules_40.csv")
    out = sys.argv[2] if len(sys.argv) > 2 else "gc_table.csv"
    labels = [r["ea_label"] for r in csv.DictReader(open(mols))]
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["ea_label", "log10_Gc"])
        for m in labels:
            w.writerow([m, f"{np.log10(gc(netlib.load(m))):.4f}"])
            print(m, flush=True)
