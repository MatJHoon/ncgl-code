#!/usr/bin/env python
import os, sys
import numpy as np
from scipy.spatial import cKDTree

cell, out_dir, n_li = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed, vseed = int(sys.argv[4]), int(sys.argv[5])
MELT_K = float(sys.argv[6]) if len(sys.argv) > 6 else 600.0
MELT_PS = float(sys.argv[7]) if len(sys.argv) > 7 else 100.0
MODEL = "nano_5.0.pt"
AMU = {"C": 12.011, "N": 14.007, "O": 15.999, "H": 1.008, "Li": 6.941, "S": 32.06, "F": 18.998}

els = open(cell + ".elements").read().split() if os.path.exists(cell + ".elements") else None
L = open(cell).read().splitlines()
nat = next(int(l.split()[0]) for l in L if l.strip().endswith("atoms"))
bx = {}
for l in L[:60]:
    for t in ("xlo xhi", "ylo yhi", "zlo zhi"):
        if l.rstrip().endswith(t):
            bx[t] = [float(v) for v in l.split()[:2]]
lo = np.array([bx[t][0] for t in ("xlo xhi", "ylo yhi", "zlo zhi")])
hi = np.array([bx[t][1] for t in ("xlo xhi", "ylo yhi", "zlo zhi")])
Lb = hi - lo
mi = next(i for i, l in enumerate(L) if l.split("#")[0].strip() == "Masses")
t2m = {}
for l in L[mi + 2:]:
    if not l.strip():
        break
    p = l.split(); t2m[int(p[0])] = float(p[1])
if els is None:
    els = [min(AMU, key=lambda k: abs(AMU[k] - t2m[t])) for t in sorted(t2m)]
assert len(els) == len(t2m), f"{len(els)} elements but {len(t2m)} types in {cell}"
ai = next(i for i, l in enumerate(L) if l.split("#")[0].strip().startswith("Atoms"))
rows = [L[ai + 2 + k].split() for k in range(nat)]
full = "full" in L[ai] or len(rows[0]) in (7, 10)    # melt.in writes atom_style full: id mol type q x y z [ix iy iz]
c = 2 if full else 1
typ = np.array([int(r[c]) for r in rows])
xyz = np.array([[float(r[c + k]) for k in ((2, 3, 4) if full else (1, 2, 3))] for r in rows])

rng = np.random.default_rng(seed)
w = (xyz - lo) % Lb
placed = []
for thr in (1.9, 1.8, 1.7, 1.6, 1.5):
    tree = cKDTree(w, boxsize=Lb)
    placed, tries = [], 0
    while len(placed) < n_li and tries < n_li * 4000:
        tries += 1
        p = rng.random(3) * Lb
        if tree.query(p, k=1)[0] < thr:
            continue
        if placed and cKDTree(np.array(placed), boxsize=Lb).query(p, k=1)[0] < thr:
            continue
        placed.append(p)
    if len(placed) >= n_li:
        print(f"  placed {n_li} Li at min-dist {thr} A (tries {tries})")
        break
if len(placed) < n_li:
    print(f"  WARNING: only placed {len(placed)}/{n_li} Li")
li = np.array(placed[:n_li]) + lo
li_t = len(els) + 1
E = els + ["Li"]

os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "data.lmp"), "w") as f:
    f.write(f"{os.path.basename(cell)} + {len(li)} Li at fixed cell\n\n")
    f.write(f"{nat + len(li)} atoms\n{li_t} atom types\n\n")
    for k, t in enumerate(("xlo xhi", "ylo yhi", "zlo zhi")):
        f.write(f"{bx[t][0]} {bx[t][1]} {t}\n")
    f.write("\nMasses\n\n")
    for i, e in enumerate(E, start=1):
        f.write(f"{i} {AMU[e]}\n")
    f.write("\nAtoms # atomic\n\n")
    i = 1
    for t, p in zip(typ, xyz):
        f.write(f"{i} {t} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n"); i += 1
    for p in li:
        f.write(f"{i} {li_t} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n"); i += 1

ES = " ".join(E)
nmelt = int(MELT_PS * 1000)
with open(os.path.join(out_dir, "mqa.in"), "w") as f:
    f.write(f"""# {os.path.basename(out_dir)}: {len(li)} Li sprayed at FIXED cell, then NPT-aniso
# melt-quench-anneal under SevenNet-Nano. Element order {ES} is taken from the cell itself, not
# assumed: masses, pair_coeff and dump_modify all have to repeat it.
units metal
atom_style atomic
boundary p p p
read_data data.lmp
""")
    for i, e in enumerate(E, start=1):
        f.write(f"mass {i} {AMU[e]}\n")
    f.write(f"""pair_style hybrid/overlay e3gnn d3 9000 1600 damp_bj pbe
pair_coeff * * e3gnn {MODEL} {ES}
pair_coeff * * d3 {ES}
timestep 0.001
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
min_style fire
thermo 200
thermo_style custom step pe fmax press
minimize 1e-4 1e-2 3000 30000
reset_timestep 0
velocity all create {MELT_K} {vseed} mom yes rot yes dist gaussian
thermo 1000
thermo_style custom step temp press vol density
thermo_modify flush yes
dump d all custom 5000 dump.lammpstrj id element type x y z
dump_modify d element {ES} sort id
restart 2000 r.a r.b
fix mq all npt temp {MELT_K} {MELT_K} 0.1 aniso 1.0 1.0 1.0
run {nmelt}
fix mq all npt temp {MELT_K} 300.0 0.1 aniso 1.0 1.0 1.0
run 100000
fix mq all npt temp 300.0 300.0 0.1 aniso 1.0 1.0 1.0
run 100000
unfix mq
write_data bulk_final.lmp
print "DONE_MQA {os.path.basename(out_dir)} density=$(density) vol=$(vol)"
""")
print(f"  wrote {out_dir}: {nat + len(li)} atoms, types {ES}, melt {MELT_K:.0f} K {MELT_PS:.0f} ps")
