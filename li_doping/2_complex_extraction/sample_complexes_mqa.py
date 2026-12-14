#!/usr/bin/env python
import sys, os, json, collections
import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

BOND_HH, BOND_XH, BRIDGE = 1.80, 1.30, 2.6
MS = int(sys.argv[4]) if len(sys.argv) > 4 else 42
AMASS = {"H": 1.008, "Li": 6.941, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "S": 32.06}
ZNUM = {"H": 1, "Li": 3, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16}
ELEMS = []
LI_T = N_T = H_T = -1
VAC = 8.0

bulk, out, sysname = sys.argv[1], sys.argv[2], sys.argv[3]

def read_data(path):
    L = open(path).read().splitlines()
    n = int(next(l for l in L if l.strip().endswith("atoms")).split()[0])
    xl = next(l for l in L if "xlo" in l).split(); yl = next(l for l in L if "ylo" in l).split()
    zl = next(l for l in L if "zlo" in l).split()
    lo = np.array([float(xl[0]), float(yl[0]), float(zl[0])])
    box = np.array([float(xl[1]) - float(xl[0]), float(yl[1]) - float(yl[0]), float(zl[1]) - float(zl[0])])
    global ELEMS, LI_T, N_T, H_T
    mi = next(i for i, l in enumerate(L) if l.split("#")[0].strip() == "Masses")
    ELEMS = []
    for l in L[mi + 2:]:
        q = l.split("#")[0].split()
        if len(q) < 2:
            if ELEMS: break
            continue
        m = float(q[1]); e = min(AMASS, key=lambda k: abs(AMASS[k] - m))
        assert abs(AMASS[e] - m) < 0.05, f"type {q[0]} mass {m} matches no element"
        ELEMS.append(e)
    assert "Li" in ELEMS and "N" in ELEMS, f"cell has no Li or no N: {ELEMS}"
    LI_T, N_T, H_T = ELEMS.index("Li") + 1, ELEMS.index("N") + 1, ELEMS.index("H") + 1
    ai = next(i for i, l in enumerate(L) if l.startswith("Atoms"))
    rows = []
    for l in L[ai + 2:]:
        if not l.strip():
            if rows: break
            continue
        p = l.split()
        ti, c0 = (1, 2) if len(p) in (5, 8) else (2, 4)
        rows.append((int(p[ti]), float(p[c0]), float(p[c0 + 1]), float(p[c0 + 2])))
    rows = rows[:n]
    typ = np.array([r[0] for r in rows])
    xyz = np.array([[r[1], r[2], r[3]] for r in rows]) - lo
    return typ, xyz, box

def main():
    typ, xyz, box = read_data(bulk)
    cell = np.diag(box)
    at = Atoms(numbers=[ZNUM[ELEMS[t - 1]] for t in typ], positions=xyz, cell=cell, pbc=True)
    at.wrap()
    xyz = at.get_positions()
    na = len(typ)

    ii, jj, SS, dd = neighbor_list("ijSd", at, max(BOND_HH, BRIDGE))
    parent = list(range(na)); adj = collections.defaultdict(list)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def union(a, b, s):
        adj[a].append((b, s)); adj[b].append((a, -s))
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb

    for a, b, s, d in zip(ii, jj, SS, dd):
        if a >= b:
            continue
        ta, tb = typ[a], typ[b]
        aLi, bLi = ta == LI_T, tb == LI_T
        if not aLi and not bLi:
            isH = (ta == H_T) or (tb == H_T)
            if (not isH and d <= BOND_HH) or (isH and d <= BOND_XH):
                union(a, b, s)
        elif aLi ^ bLi:
            other = tb if aLi else ta
            if other == N_T and d <= BRIDGE:
                union(a, b, s)

    comp = collections.defaultdict(list)
    for q in range(na):
        comp[find(q)].append(q)

    n_mol_cell = int(round(int((typ != LI_T).sum()) / MS))
    os.makedirs(out, exist_ok=True)
    made = []; iso_li = 0; idx = 0
    for root, atoms in sorted(comp.items(), key=lambda kv: -len(kv[1])):
        t = typ[atoms]
        nli = int((t == LI_T).sum()); norg = int((t != LI_T).sum())
        nmol = int(round(norg / MS))
        if nmol == 0:
            iso_li += nli; continue
        off = {atoms[0]: np.zeros(3)}; st = [atoms[0]]; aset = set(atoms)
        while st:
            a = st.pop()
            for b, s in adj[a]:
                if b in aset and b not in off:
                    off[b] = off[a] + s; st.append(b)
        U = np.array([xyz[a] + off.get(a, np.zeros(3)) @ cell for a in atoms])
        U -= U.min(0) - VAC
        cbox = U.max(0) + VAC
        et = t
        present = [e for e in range(1, len(ELEMS) + 1) if (et == e).any()]
        cnts = [int((et == e).sum()) for e in present]
        idx += 1
        name = f"cplx_{idx:02d}"
        cdir = os.path.join(out, name); os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, "POSCAR"), "w") as fo:
            fo.write(f"{sysname} {name} m{nmol}L{nli} ({len(atoms)} atoms)\n1.0\n"
                     f"{cbox[0]:.5f} 0 0\n0 {cbox[1]:.5f} 0\n0 0 {cbox[2]:.5f}\n")
            fo.write(" ".join(ELEMS[e - 1] for e in present) + "\n" + " ".join(map(str, cnts)) + "\nCartesian\n")
            for e in present:
                for q in range(len(atoms)):
                    if et[q] == e:
                        r = U[q]; fo.write(f"{r[0]:.5f} {r[1]:.5f} {r[2]:.5f}\n")
        with open(os.path.join(cdir, "structure.xyz"), "w") as fo:
            fo.write(f"{len(atoms)}\n{sysname} {name}: {nmol} mol + {nli} Li\n")
            for e in present:
                for q in range(len(atoms)):
                    if et[q] == e:
                        r = U[q]; fo.write(f"{ELEMS[e - 1]} {r[0]:.5f} {r[1]:.5f} {r[2]:.5f}\n")
        meta = dict(name=name, sysname=sysname, n_mol=nmol, n_li=nli, n_atoms=len(atoms),
                    category=f"{nmol}mol_{nli}Li", bridged=(nmol >= 2),
                    box=[round(float(x), 3) for x in cbox])
        json.dump(meta, open(os.path.join(cdir, "meta.json"), "w"), indent=1)
        made.append(meta)

    by_nmol = collections.Counter(m["n_mol"] for m in made)
    by_cat = collections.Counter(m["category"] for m in made)
    n_bridged = sum(1 for m in made if m["bridged"])
    tot_mol = sum(m["n_mol"] for m in made); tot_li = sum(m["n_li"] for m in made)
    summary = dict(sysname=sysname, n_complexes=len(made), n_bridged=n_bridged,
                   n_single=len(made) - n_bridged, isolated_li=iso_li,
                   total_mol_in_complexes=tot_mol, total_li_in_complexes=tot_li,
                   by_n_mol=dict(sorted(by_nmol.items())), by_category=dict(sorted(by_cat.items())),
                   bridge_cut=BRIDGE, complexes=made)
    json.dump(summary, open(os.path.join(out, "complex_summary.json"), "w"), indent=1)
    print(f"\n{sysname}: {len(made)} complexes ({n_bridged} bridged [>=2 mol], "
          f"{len(made)-n_bridged} single-molecule), isolated Li (no mol) = {iso_li}")
    print(f"  molecules in complexes: {tot_mol}/{n_mol_cell} ; "
          f"Li in complexes: {tot_li}/{tot_li + iso_li}")
    print(f"  by n_molecules: {dict(sorted(by_nmol.items()))}")
    print(f"  top categories: {dict(sorted(by_cat.items(), key=lambda kv:-kv[1])[:10])}")
    return summary

if __name__ == "__main__":
    main()
