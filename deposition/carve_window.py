#!/usr/bin/env python
import sys

import numpy as np

CTOP = float(sys.argv[7]) if len(sys.argv) > 7 else 15.54
FILM, NSUB, MS, ZLO_R, W, OUT = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                 float(sys.argv[4]), float(sys.argv[5]), sys.argv[6])
ZLO = CTOP + ZLO_R

L = open(FILM).read().splitlines()
hdr_counts, hdr_types, box = {}, {}, {}
for l in L[:40]:
    t = l.split("#")[0].strip()
    for k in ("atoms", "bonds", "angles", "dihedrals", "impropers"):
        if t.endswith(" " + k):
            hdr_counts[k] = int(t.split()[0])
    for k in ("atom types", "bond types", "angle types", "dihedral types", "improper types"):
        if t.endswith(k):
            hdr_types[k] = int(t.split()[0])
    for k in ("xlo xhi", "ylo yhi", "zlo zhi"):
        if t.endswith(k):
            box[k] = [float(v) for v in t.split()[:2]]

def section(name):
    for i, l in enumerate(L):
        if l.split("#")[0].strip() == name:
            out = []
            for m in L[i + 2:]:
                if not m.strip():
                    if out:
                        break
                    continue
                if m.split("#")[0].strip() and not m.split()[0].lstrip("-").isdigit():
                    break
                out.append(m)
            return out
    return []

at = section("Atoms")
rows = [l.split() for l in at]
ids = np.array([int(r[0]) for r in rows]); o = np.argsort(ids)
rows = [rows[k] for k in o]; ids = ids[o]
mol = np.array([int(r[1]) for r in rows])
xyz = np.array([[float(r[4]), float(r[5]), float(r[6])] for r in rows])
keep_org = ids > NSUB
org_rows = [r for r, k in zip(rows, keep_org) if k]
assert len(org_rows) % MS == 0, f"{len(org_rows)} organic atoms, molsize {MS}"
oz = xyz[keep_org]
nmol = len(org_rows) // MS
cen = np.array([oz[m * MS:(m + 1) * MS, 2].mean() for m in range(nmol)])
sel_mol = np.nonzero((cen >= ZLO) & (cen < ZLO + W))[0]
sel_atom_ids = set()
for m in sel_mol:
    for r in org_rows[m * MS:(m + 1) * MS]:
        sel_atom_ids.add(int(r[0]))
print(f"window z-CTOP [{ZLO_R:.1f}, {ZLO_R+W:.1f}): {len(sel_mol)} molecules, "
      f"{len(sel_atom_ids)} atoms")

remap, newmol, out_atoms = {}, {}, []
for i, m in enumerate(sel_mol, start=1):
    newmol[int(m)] = i
n = 0
for m in sel_mol:
    for r in org_rows[m * MS:(m + 1) * MS]:
        n += 1
        remap[int(r[0])] = n
        z = (float(r[6]) - ZLO) % W
        out_atoms.append(f"{n} {newmol[int(m)]} {r[2]} {r[3]} {r[4]} {r[5]} {z:.6f}")

def filt(name, nat):
    ln = []
    for l in section(name):
        p = l.split()
        a = [int(x) for x in p[2:2 + nat]]
        if all(x in remap for x in a):
            ln.append((p[1], [remap[x] for x in a]))
    return ln

topo = {k: filt(k.capitalize(), v) for k, v in
        (("bonds", 2), ("angles", 3), ("dihedrals", 4), ("impropers", 4))}
bx = box["xlo xhi"], box["ylo yhi"]
with open(OUT, "w") as f:
    f.write(f"# {len(sel_mol)} molecules carved from {FILM} at z-CTOP "
            f"[{ZLO_R:.1f}, {ZLO_R+W:.1f}); z-periodic, coordinates wrapped into the window\n\n")
    f.write(f"{n} atoms\n")
    for k, nat in (("bonds", 2), ("angles", 3), ("dihedrals", 4), ("impropers", 4)):
        f.write(f"{len(topo[k])} {k}\n")
    f.write("\n")
    for k in ("atom types", "bond types", "angle types", "dihedral types", "improper types"):
        if k in hdr_types:
            f.write(f"{hdr_types[k]} {k}\n")
    f.write(f"\n{bx[0][0]} {bx[0][1]} xlo xhi\n{bx[1][0]} {bx[1][1]} ylo yhi\n0.0 {W} zlo zhi\n")
    for name in ("Masses", "Pair Coeffs", "Bond Coeffs", "Angle Coeffs",
                 "Dihedral Coeffs", "Improper Coeffs"):
        sec = section(name)
        if sec:
            f.write(f"\n{name}\n\n" + "\n".join(sec) + "\n")
    f.write("\nAtoms\n\n" + "\n".join(out_atoms) + "\n")
    for k, name in (("bonds", "Bonds"), ("angles", "Angles"),
                    ("dihedrals", "Dihedrals"), ("impropers", "Impropers")):
        if topo[k]:
            f.write(f"\n{name}\n\n")
            for i, (t, a) in enumerate(topo[k], 1):
                f.write(f"{i} {t} " + " ".join(str(x) for x in a) + "\n")
print(f"wrote {OUT}: {n} atoms, " + ", ".join(f"{len(topo[k])} {k}" for k in topo))
