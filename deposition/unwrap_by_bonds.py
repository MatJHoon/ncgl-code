"""Unwrap every bonded molecule of a LAMMPS data file (full style) along its bonds and report the number of
molecules, those wider than 25 A, the largest molecular extent and the longest bond.

Usage: python unwrap_by_bonds.py <data.lmp>
"""
import sys, os
import numpy as np
from collections import deque

def read(path):
    L = open(path).read().split('\n')
    natoms = nbonds = 0; box = {}
    for s in L[:40]:
        t = s.strip()
        if t.endswith('atoms'): natoms = int(t.split()[0])
        if t.endswith('bonds'): nbonds = int(t.split()[0])
        for d in 'xyz':
            if t.endswith(f'{d}lo {d}hi'):
                a, b = t.split()[:2]; box[d] = (float(a), float(b))
    idx = {s.strip().split()[0]: i for i, s in enumerate(L)
           if s.strip() and s.strip().split()[0] in ('Atoms', 'Bonds')}
    ai = idx['Atoms'] + 2
    rows = [s.split() for s in L[ai:ai + natoms]]
    ids = np.array([int(p[0]) for p in rows])          # atom ids may have gaps after deletions
    nmax = int(ids.max())
    mol = np.zeros(nmax + 1, np.int32); xyz = np.zeros((nmax + 1, 3))
    for p in rows:
        i = int(p[0])
        mol[i] = int(p[1]); xyz[i] = (float(p[4]), float(p[5]), float(p[6]))
    bi = idx['Bonds'] + 2
    bonds = np.empty((nbonds, 2), np.int32)
    for k, s in enumerate(L[bi:bi + nbonds]):
        p = s.split(); bonds[k] = (int(p[2]), int(p[3]))
    Lx = np.array([box[d][1] - box[d][0] for d in 'xyz'])
    return mol, xyz, bonds, Lx, ids

def unwrap(mol, xyz, bonds, Lbox, ids):
    n = len(mol)
    adj = [[] for _ in range(n)]
    for a, b in bonds:
        adj[a].append(b); adj[b].append(a)
    out = np.array(xyz, copy=True)
    seen = np.zeros(n, bool)
    maxbond = 0.0
    for s in ids:
        if seen[s] or mol[s] == 0: continue
        seen[s] = True; q = deque([s])
        while q:
            i = q.popleft()
            for j in adj[i]:
                if seen[j]: continue
                d = out[j] - out[i]
                d -= Lbox * np.round(d / Lbox)
                out[j] = out[i] + d
                maxbond = max(maxbond, float(np.linalg.norm(d)))
                seen[j] = True; q.append(j)
    return out, maxbond

def extent(mol, pos, ids, bonds):
    # molecules without bonds in the data file (the C60 substrate) are not unwrapped and are skipped
    ids = ids[np.isin(mol[ids], np.unique(mol[bonds.ravel()]))]
    order = ids[np.argsort(mol[ids], kind='stable')]
    m = mol[order]; p = pos[order]
    cuts = np.flatnonzero(np.diff(m)) + 1
    worst = 0.0; nmol = 0; bad = 0
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(m)]):
        sp = (p[a:b].max(0) - p[a:b].min(0)).max()
        worst = max(worst, sp); nmol += 1
        if sp > 25.0: bad += 1
    return nmol, bad, worst

if __name__ == '__main__':
    p = sys.argv[1]
    mol, xyz, bonds, Lbox, ids = read(p)
    pos, maxbond = unwrap(mol, xyz, bonds, Lbox, ids)
    nmol, bad, worst = extent(mol, pos, ids, bonds)
    print(f"{os.path.basename(os.path.dirname(p)):34s} molecules {nmol:4d} "
          f"wider than 25 A {bad:3d}  max extent {worst:6.2f} A  longest bond {maxbond:5.3f} A", flush=True)
