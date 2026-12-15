#!/usr/bin/env python
"""Li gap states of the Li-doped films from the ORCA single points.

Layout (one directory per host; labels and CPCM epsilon in cpcm_epsilon.csv):
  <jobs>/<label>/monomer/complex.out          isolated host molecule (HOMO/LUMO reference)
  <jobs>/<label>/complexes/cplx_NN_mM/        whole Li-N complexes            (gen_jobs.py)
  <jobs>/<label>/overcap/<label>_cK_ovNN_mM/  fragments of complexes > 700 atoms (fragment_overcap.py)
  <jobs>/<label>/partition/fNNN_mM/           whole-cell partition (partition_cell.py);
                                              when present it replaces the two sets above
For every complex or fragment the multiplicity with the lowest energy is kept, and its n_Li
highest occupied spin orbitals are the Li gap states (energies in eV). n_mol is the number of
host molecules in the complex or fragment, (atoms - n_Li) / atoms of the monomer.

Usage: python collect_gap_states.py <jobs> [--out gap_states.json]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np


def orbitals(path):
    if not os.path.exists(path):
        return None
    T = open(path).read()
    if "ORCA TERMINATED NORMALLY" not in T or "ORBITAL ENERGIES" not in T:
        return None
    blk = T.split("ORBITAL ENERGIES")[-1]
    for stop in ("MOLECULAR ORBITALS", "MULLIKEN", "LOEWDIN", "\n *** "):
        if stop in blk:
            blk = blk.split(stop)[0]
    sets, cur, name, u = {}, [], "alpha", False
    for l in blk.splitlines():
        if "SPIN UP ORBITALS" in l:
            u = True
            if cur:
                sets[name] = cur
            cur, name = [], "alpha"
            continue
        if "SPIN DOWN ORBITALS" in l:
            if cur:
                sets[name] = cur
            cur, name = [], "beta"
            continue
        p = l.split()
        if len(p) == 4 and p[0].isdigit():
            try:
                cur.append((float(p[1]), float(p[3])))
            except ValueError:
                pass
    if cur:
        sets[name] = cur
    if not sets:
        return None
    sets["_u"] = u
    return sets


def energy(path):
    for l in reversed(open(path).read().splitlines()):
        if "FINAL SINGLE POINT ENERGY" in l:
            return float(l.split()[-1])


def natoms(inp):
    T = open(inp).read().split("* xyz")[1].split("\n*")[0].strip().splitlines()[1:]
    el = [l.split()[0] for l in T if l.split()]
    return len(el), sum(e == "Li" for e in el)


def job_dirs(root):
    part = sorted(glob.glob(f"{root}/partition/f*_m*"))
    if part:
        return part
    return sorted(glob.glob(f"{root}/complexes/cplx_*_m*")) + \
        sorted(glob.glob(f"{root}/overcap/*_ov*_m*"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--eps", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "cpcm_epsilon.csv"))
    ap.add_argument("--out", default="gap_states.json")
    a = ap.parse_args()
    hosts = [r["host"] for r in csv.DictReader(open(a.eps))]

    out = {}
    for sp in sorted(hosts):
        root = os.path.join(a.jobs, sp)
        m = orbitals(f"{root}/monomer/complex.out")
        if m is None:
            continue
        H = max(e for o, e in m["alpha"] if o > 0.5)
        L = min(e for o, e in m["alpha"] if o <= 0.5)
        na = natoms(f"{root}/monomer/complex.inp")[0]
        best = {}
        for d in job_dirs(root):
            mm = re.match(r"(.+)_m(\d+)$", os.path.basename(d))
            o = d + "/complex.out"
            if not mm or orbitals(o) is None:
                continue
            e = energy(o)
            if e is None:
                continue
            cid = mm.group(1)
            if cid not in best or e < best[cid][0]:
                best[cid] = (e, int(mm.group(2)), o, d + "/complex.inp")
        st = []
        for cid, (e, mu, o, inp) in sorted(best.items()):
            g = re.search(r"(\d+) Li[,\s]", open(inp).readline())
            if not g or int(g.group(1)) == 0:
                continue
            nli = int(g.group(1))
            nmol = (natoms(inp)[0] - nli) // na
            s = orbitals(o)
            occ = []
            for ch in (("alpha", "beta") if s["_u"] else ("alpha",)):
                occ += [(en, oc) for oc, en in s[ch] if oc > 0.5]
            occ.sort(key=lambda t: -t[0])
            el = 0.0
            for en, oc in occ:
                if el >= nli - 1e-6:
                    break
                st.append(dict(cplx=cid, mult=mu, nli=nli, n_mol=nmol, E=en, occ=min(oc, nli - el),
                               p=(en - H) / (L - H), depth=L - en))
                el += oc
        if not st:
            continue
        d_ = np.array([x["depth"] for x in st])
        out[sp] = dict(H=H, L=L, gap=L - H, n_cplx=len(best), states=st)
        print(f"{sp:<11} {len(best):>4} complexes {round(sum(x['occ'] for x in st)):>4} Li"
              f"   depth below LUMO {d_.mean():.3f} +- {d_.std(ddof=1):.3f} eV")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out} ({len(out)} hosts)")


if __name__ == "__main__":
    main()
