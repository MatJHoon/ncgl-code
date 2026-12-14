#!/usr/bin/env python
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cells import CELL, NAME

ORDER = ["BPhen", "BCP", "EA1-2-AA3", "EA1-3-AA3", "EA2-1-AA3", "EA2-5-AA2",
         "EA3-1-AA3", "EA3-3-AA3", "EA4-1-AA3", "EA4-5-AA3", "EA5-13-AA3", "EA5-14-AA3"]

def header(extra):
    L = [
        "Li binding energies in the Li-doped melt-quench-anneal cells (SevenNet-Nano 5.0 + D3(BJ) single points)",
        "  delta_E = E(cell) - E(cell without that Li) - E(isolated Li atom); negative = bound; no relaxation after removal.",
        "  E(isolated Li) = -0.743843 eV. 12 cells x 200 Li = 2400 entries.",
        "  n_N   = number of N atoms within 2.6 A of the Li (periodic); n_mol = number of distinct host molecules supplying them.",
        "  label = '<host>_Li###' (rank of the Li by atom id within its cell); lmp_id = atom id in mqa_cells/<host>/bulk_final.lmp.",
        "  Energies in eV.",
    ]
    L += [extra]
    return "".join(f"# {l}\n".rstrip() + "\n" if l else "#\n" for l in L)

def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else HERE
    os.makedirs(out, exist_ok=True)
    rec = {}
    for sp in ORDER:
        a = np.loadtxt(os.path.join(HERE, "out", sp, "li_bind.tsv"))
        lid = a[:, 1].astype(int)
        ordinal = np.argsort(np.argsort(lid)) + 1
        r = [dict(sp=sp, lab=f"{NAME[sp]}_Li{o:03d}", lid=int(l), nN=int(n), nm=int(m),
                  Em=float(e), dr=float(d), b=float(bb))
             for o, l, n, m, e, d, bb in zip(ordinal, lid, a[:, 2], a[:, 3],
                                             a[:, 4], a[:, 5], a[:, 6])]
        rec[sp] = sorted(r, key=lambda x: (x["nN"], x["b"]))

    p1 = os.path.join(out, "li_binding.dat")
    with open(p1, "w") as f:
        f.write(header("COLUMNS   label   n_N   delta_E[eV]"))
        f.write(f"# {'label':<16s} {'n_N':>4s} {'delta_E':>11s}\n")
        for sp in ORDER:
            for r in rec[sp]:
                f.write(f"  {r['lab']:<16s} {r['nN']:4d} {r['b']:11.6f}\n")

    p2 = os.path.join(out, "li_binding_full.dat")
    with open(p2, "w") as f:
        f.write(header("COLUMNS   species  label  lammps_id  n_N  n_mol  "
                       "E_cell_minus_Li[eV]  dE_removal[eV]  delta_E[eV]\n"
                       "#           n_mol = how many DISTINCT host molecules supply those N.\n"
                       "#           dE_removal = E(cell) - E(cell minus Li); delta_E subtracts "
                       "E(isolated Li) from it."))
        f.write(f"# {'species':<10s} {'label':<16s} {'lmp_id':>7s} {'n_N':>4s} {'n_mol':>6s} "
                f"{'E_minus_Li':>16s} {'dE_removal':>12s} {'delta_E':>11s}\n")
        for sp in ORDER:
            for r in rec[sp]:
                f.write(f"  {sp:<10s} {r['lab']:<16s} {r['lid']:7d} {r['nN']:4d} {r['nm']:6d} "
                        f"{r['Em']:16.6f} {r['dr']:12.6f} {r['b']:11.6f}\n")
    for p in (p1, p2):
        print(f"  wrote {p}  ({os.path.getsize(p)/1024:.0f} KB, "
              f"{sum(1 for l in open(p) if not l.startswith('#'))} data rows)")

if __name__ == "__main__":
    main()
