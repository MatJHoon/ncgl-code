#!/usr/bin/env python
"""ORCA inputs for Li-N complexes above the 700-atom limit, split into Li clusters.

Complexes are built from the cell as in gen_jobs.py (heavy-heavy <= 1.80 A, X-H <= 1.30 A,
Li-N <= 2.6 A). Each complex with more than 700 atoms is split by clustering its Li at
Li-Li <= 5.5 A; a fragment holds the Li of one cluster and every molecule they coordinate
(molecules shared between clusters are duplicated, so each Li is in exactly one fragment).
Writes <out>/<label>_c<K>_ov<NN>_m<mult>/complex.inp.

Usage: python fragment_overcap.py <bulk_final.lmp> <label> <epsilon> [--out-dir DIR]
"""
import argparse
import collections
import os

import numpy as np
from scipy.spatial import cKDTree

BOND_HH, BOND_XH, LIN, DUP, CAP = 1.80, 1.30, 2.6, 5.5, 700
AMU2EL = {12.011: "C", 14.007: "N", 1.008: "H", 6.941: "Li", 15.999: "O"}
HEAD = ("! {ks} B3LYP 6-31G* def2/J RIJCOSX TightSCF CPCM\n"
        "%cpcm epsilon {eps} refrac 1.4 end\n"
        "%pal nprocs 28 end\n%scf maxiter 300 end\n%maxcore 3000\n")


def read(fn):
    L = open(fn).read().splitlines()
    nat = next(int(l.split()[0]) for l in L if l.strip().endswith("atoms"))
    box = []
    for ax in "xyz":
        l = next(x for x in L if x.strip().endswith(f"{ax}lo {ax}hi"))
        box.append(float(l.split()[1]) - float(l.split()[0]))
    mi = next(i for i, l in enumerate(L) if l.split("#")[0].strip() == "Masses")
    t2e = {}
    for l in L[mi + 2:]:
        if not l.strip():
            break
        p = l.split()
        t2e[int(p[0])] = AMU2EL[min(AMU2EL, key=lambda m: abs(m - float(p[1])))]
    ai = next(i for i, l in enumerate(L) if l.split("#")[0].strip().startswith("Atoms")) + 2
    rows = [L[ai + k].split() for k in range(nat)]
    el = np.array([t2e[int(r[1])] for r in rows])
    X = np.array([[float(r[2]), float(r[3]), float(r[4])] for r in rows])
    return el, X % np.array(box), np.array(box)


def components(n, edges):
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in edges:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    g = collections.defaultdict(list)
    for i in range(n):
        g[f(i)].append(i)
    return list(g.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("label")
    ap.add_argument("eps", type=float)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    sp, eps = a.label, a.eps

    el, X, box = read(a.cell)
    T = cKDTree(X, boxsize=box)
    isH, isLi, isN = el == "H", el == "Li", el == "N"
    cov = []
    for i, j in T.query_pairs(BOND_HH):
        if isLi[i] or isLi[j]:
            continue
        lim = BOND_XH if (isH[i] or isH[j]) else BOND_HH
        d = X[i] - X[j]; d -= np.round(d / box) * box
        if np.linalg.norm(d) <= lim:
            cov.append((int(i), int(j)))
    mols = [sorted(m) for m in components(len(el), cov) if not isLi[list(m)[0]]]
    MS = len(mols[0])
    molof = {i: k for k, m in enumerate(mols) for i in m}
    bond = collections.defaultdict(list)
    for i, j in cov:
        bond[i].append(j); bond[j].append(i)
    edges, coord = [], collections.defaultdict(set)
    NA = len(el)
    for i, j in T.query_pairs(LIN):
        if isLi[i] ^ isLi[j]:
            li, o = (i, j) if isLi[i] else (j, i)
            if isN[o]:
                d = X[i] - X[j]; d -= np.round(d / box) * box
                if np.linalg.norm(d) <= LIN:
                    edges.append((li, NA + molof[o]))
                    coord[li].add((molof[o], o))
    ci = 0
    for cc in components(NA + len(mols), edges):
        lis = sorted(x for x in cc if x < NA and isLi[x])
        nm = sum(1 for x in cc if x >= NA)
        if not lis or nm * MS + len(lis) <= CAP:
            continue
        ci += 1
        par = {x: x for x in lis}

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        sub = cKDTree(X[lis] % box, boxsize=box)
        for p, q in sub.query_pairs(DUP):
            ra, rb = f(lis[p]), f(lis[q])
            if ra != rb:
                par[ra] = rb
        fr = collections.defaultdict(list)
        for x in lis:
            fr[f(x)].append(x)
        for k, (root, grp) in enumerate(sorted(fr.items(), key=lambda t: -len(t[1])), 1):
            mids = sorted({m for li in grp for m, _ in coord[li]})
            pos = {}
            for mi in mids:
                idx = mols[mi]
                anchor = next(j for li in grp for m, j in coord[li] if m == mi)
                p0 = {anchor: X[anchor].copy()}
                q = [anchor]
                while q:
                    u = q.pop()
                    for v in bond[u]:
                        if v in p0:
                            continue
                        d = X[v] - X[u]; d -= np.round(d / box) * box
                        p0[v] = p0[u] + d; q.append(v)
                assert len(p0) == len(idx)
                pos.update(p0)
            for li in grp:
                m0, j0 = sorted(coord[li])[0]
                d = X[li] - X[j0]; d -= np.round(d / box) * box
                pos[li] = pos[j0] + d
            ids = [x for mi in mids for x in mols[mi]] + grp
            P = np.array([pos[x] for x in ids]); P -= P.mean(0)
            nl = len(grp)
            na = len(mids) * MS + nl
            assert na <= CAP, (sp, k, na)
            tag = f"{sp}_c{ci}_ov{k:02d}"
            for mult in ((3, 5) if nl % 2 == 0 else (2, 4)):
                d_ = os.path.join(a.out_dir, f"{tag}_m{mult}")
                os.makedirs(d_, exist_ok=True)
                with open(os.path.join(d_, "complex.inp"), "w") as fh:
                    fh.write(f"# {sp} fragment {k}: {len(mids)} molecules, {nl} Li, {na} atoms\n")
                    fh.write(HEAD.format(ks="UKS", eps=eps))
                    fh.write(f"* xyz 0 {mult}\n")
                    for x, p in zip(ids, P):
                        fh.write(f"{el[x]} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
                    fh.write("*\n")
            print(f"{tag}: {len(mids)} molecules, {nl} Li, {na} atoms")


if __name__ == "__main__":
    main()
