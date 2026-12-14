#!/usr/bin/env python
"""ORCA inputs for a whole-cell Li-cluster partition (used for EA5-14-AA3).

All Li of the cell are clustered at Li-Li <= 5.5 A (minimum image). A fragment holds the Li of
one cluster and every molecule they coordinate (Li-N <= 2.6 A); molecules shared between
clusters are duplicated, so each Li is in exactly one fragment. Molecules are unwrapped along
their bonds. Writes <out>/f<NNN>_m<mult>/complex.inp and <out>/index.json.

Usage: python partition_cell.py <bulk_final.lmp> <label> <epsilon> [--cut 5.5] [--out-dir DIR]
"""
import argparse
import collections
import json
import os

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

BOND_HH, BOND_XH, BRIDGE = 1.80, 1.30, 2.6
AMASS = {"H": 1.008, "Li": 6.941, "C": 12.011, "N": 14.007,
         "O": 15.999, "F": 18.998, "S": 32.06}


def read_data(path):
    L = open(path).read().splitlines()
    n = int(next(l for l in L if l.strip().endswith("atoms")).split()[0])
    xl = next(l for l in L if "xlo" in l).split()
    yl = next(l for l in L if "ylo" in l).split()
    zl = next(l for l in L if "zlo" in l).split()
    lo = np.array([float(xl[0]), float(yl[0]), float(zl[0])])
    box = np.array([float(xl[1]) - float(xl[0]), float(yl[1]) - float(yl[0]),
                    float(zl[1]) - float(zl[0])])
    mi = next(i for i, l in enumerate(L) if l.split("#")[0].strip() == "Masses")
    elems = []
    for l in L[mi + 1:]:
        p = l.split("#")[0].split()
        if not p:
            if elems:
                break
            continue
        if not p[0].isdigit():
            break
        elems.append(min(AMASS, key=lambda e: abs(AMASS[e] - float(p[1]))))
    ai = next(i for i, l in enumerate(L) if l.split("#")[0].strip() == "Atoms")
    rows = []
    for l in L[ai + 1:]:
        p = l.split("#")[0].split()
        if len(p) < 5:
            if rows:
                break
            continue
        ti, c0 = (1, 2) if len(p) in (5, 8) else (2, 4)
        rows.append((int(p[0]) - 1, int(p[ti]), float(p[c0]), float(p[c0 + 1]), float(p[c0 + 2])))
        if len(rows) == n:
            break
    typ = np.zeros(n, int); pos = np.zeros((n, 3))
    for i, t, x, y, z in rows:
        typ[i] = t; pos[i] = (x, y, z)
    return [elems[t - 1] for t in typ], pos - lo, box


ap = argparse.ArgumentParser()
ap.add_argument("cell")
ap.add_argument("label")
ap.add_argument("eps", type=float)
ap.add_argument("--cut", type=float, default=5.5)
ap.add_argument("--out-dir", default=".")
A = ap.parse_args()
SP, EPS, CUT, OUT, CELL = A.label, A.eps, A.cut, A.out_dir, A.cell

sym, pos, box = read_data(CELL)
at = Atoms(symbols=sym, positions=pos, cell=box, pbc=True)
isli = np.array([s == "Li" for s in sym]); isn = np.array([s == "N" for s in sym])
heavy = np.array([s not in ("H", "Li") for s in sym])
i, j, S, d = neighbor_list("ijSd", at, max(BOND_HH, BRIDGE))
cov = np.where(heavy[i] & heavy[j], d <= BOND_HH, d <= BOND_XH) & ~isli[i] & ~isli[j]
g = collections.defaultdict(list); sh = collections.defaultdict(dict)
for a, b, s in zip(i[cov], j[cov], S[cov]):
    g[a].append((b, s))
mol = np.full(len(sym), -1); members = collections.defaultdict(list); shifts = {}
m = 0
for r in range(len(sym)):
    if mol[r] >= 0 or isli[r]:
        continue
    mol[r] = m; sd = {r: np.zeros(3)}; q = [r]; members[m].append(r)
    while q:
        a = q.pop()
        for b, s in g[a]:
            if mol[b] < 0:
                mol[b] = m; sd[b] = sd[a] + s; members[m].append(b); q.append(b)
    shifts[m] = sd; m += 1
lis = list(np.where(isli)[0])
bri = ((isli[i] & isn[j]) | (isn[i] & isli[j])) & (d <= BRIDGE) & (i < j)
touch = collections.defaultdict(dict)
for a, b, s in zip(i[bri], j[bri], S[bri]):
    if isli[a]:
        li, nn, sv = a, b, s
    else:
        li, nn, sv = b, a, -s
    touch[li].setdefault(mol[nn], (nn, sv))

L = np.array([pos[x] for x in lis]); n = len(lis)
par = list(range(n))
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for a in range(n):
    v = L - L[a]; v -= np.round(v / box) * box
    for b in np.where(np.linalg.norm(v, axis=1) <= CUT)[0]:
        if b != a:
            par[find(a)] = find(b)
cl = collections.defaultdict(list)
for k, x in enumerate(lis):
    cl[find(k)].append(x)

adjs = collections.defaultdict(list)
for a, b, sv in zip(i[cov], j[cov], S[cov]):
    adjs[a].append((b, sv)); adjs[b].append((a, -sv))
for a, b, sv in zip(i[bri], j[bri], S[bri]):
    adjs[a].append((b, sv)); adjs[b].append((a, -sv))

frags = []
wrapped = 0
for grp in cl.values():
    nodes = set(grp)
    for li in grp:
        for mi in touch[li]:
            nodes |= set(members[mi])
    root = grp[0]
    shift = {root: np.zeros(3)}
    bad = False
    for seed in grp:
        if seed not in shift:
            v = pos[seed] - pos[root]
            shift[seed] = -np.round(v / box)
        q = collections.deque([seed])
        while q:
            a = q.popleft()
            for b, sv in adjs[a]:
                if b not in nodes:
                    continue
                if b not in shift:
                    shift[b] = shift[a] + sv; q.append(b)
                elif not np.allclose(shift[b], shift[a] + sv):
                    bad = True
    if bad:
        wrapped += 1
    atoms = [(sym[a], pos[a] + shift[a] * box) for a in sorted(nodes) if a in shift]
    frags.append((len(atoms), len(grp), atoms, tuple(sorted(grp))))
if wrapped:
    print(f"  WARNING: {wrapped} fragments close a cycle with a net shift (self-wrapping)")
frags.sort(key=lambda f: -f[0])

os.makedirs(OUT, exist_ok=True)
recs = []
for k, (na, nli, atoms, liidx) in enumerate(frags, 1):
    big = na > 450
    nt = 24 if big else (8 if na <= 120 else (16 if na <= 350 else 20))
    P = np.array([p for _, p in atoms]); P -= P.mean(0)
    for mult in ([2, 4] if nli % 2 else [1, 3]):
        tag = f"f{k:03d}_m{mult}"
        dd = f"{OUT}/{tag}"
        os.makedirs(dd, exist_ok=True)
        ks = "RKS" if mult == 1 else "UKS"
        with open(f"{dd}/complex.inp", "w") as fh:
            fh.write(f"# {SP} fragment {k}: {nli} Li, {na} atoms, Li-Li cutoff {CUT} A\n")
            fh.write(f"! {ks} B3LYP 6-31G* def2/J RIJCOSX TightSCF CPCM\n")
            fh.write(f"%cpcm epsilon {EPS} refrac 1.4\n"
                     f"        surfacetype vdw_gaussian num_leb 110 end\n")
            mc = 5500 if big else 3000
            fh.write(f"%pal nprocs {nt} end\n"
                     f"%scf maxiter 500\n  CNVTRAH false\nend\n%maxcore {mc}\n")
            fh.write(f"* xyz 0 {mult}\n")
            for (s, _), p in zip(atoms, P):
                fh.write(f"  {s:<3s}{p[0]:18.12f}{p[1]:18.12f}{p[2]:18.12f}\n")
            fh.write("*\n")
    recs.append({"k": k, "n_atoms": na, "n_li": nli,
                 "li_idx": [int(x) for x in liidx]})
json.dump({"cell": os.path.basename(CELL), "label": SP, "eps": EPS, "cutoff": CUT, "frags": recs},
          open(f"{OUT}/index.json", "w"), indent=1)
tot = sum(r["n_atoms"] for r in recs)
print(f"{len(recs)} fragments, {tot} atoms (cell {len(sym)}, {tot/len(sym):.2f}x), "
      f"{sum(r['n_li'] for r in recs)} Li covered of {n}")
print(f"  ORCA jobs: {2*len(recs)}")
