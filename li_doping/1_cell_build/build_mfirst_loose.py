#!/usr/bin/env python
"""Reference-host Li cell: 200 molecules packed loosely in a cubic box of edge L, 200 Li placed at
random positions away from all atoms, and the SevenNet-Nano + D3 melt-quench-anneal input.

Usage: python build_mfirst_loose.py <out_dir> <L> <pack_seed> <li_seed> <velocity_seed> <molecule.mol> [model.pt]
       molecule.mol: LAMMPS molecule file with types 1 = C, 2 = N, 3 = H
"""
import sys, os, subprocess
import numpy as np
from scipy.spatial import cKDTree

OUT, L, PSEED, LISEED, VSEED = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
MOL = sys.argv[6]
MODEL = os.path.abspath(sys.argv[7]) if len(sys.argv) > 7 else "nano_5.0.pt"
PACKMOL = "packmol"
NMOL, NLI = 200, 200
MS = next(int(l.split()[0]) for l in open(MOL) if l.strip().endswith("atoms"))
T2S = {1: "C", 2: "N", 3: "H"}; E2T = {"C": 1, "N": 2, "H": 3, "Li": 4}
S2M = {1: 12.011, 2: 14.007, 3: 1.008, 4: 6.941}
os.makedirs(OUT, exist_ok=True)

def read_bphen():
    Ls = open(MOL).read().splitlines(); nc = Ls.index("Coords"); nt = Ls.index("Types")
    coords = np.array([[float(x) for x in Ls[nc + 2 + i].split()[1:4]] for i in range(MS)])
    elems = [T2S[int(Ls[nt + 2 + i].split()[1])] for i in range(MS)]
    return elems, coords - coords.mean(0)

def main():
    elems, bp = read_bphen()
    with open(f"{OUT}/bphen_pure.xyz", "w") as f:
        f.write(f"{MS}\nBPhen\n")
        for s, p in zip(elems, bp): f.write(f"{s} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    lo, hi = 1.0, L - 1.0
    with open(f"{OUT}/pack.inp", "w") as f:
        f.write(f"tolerance 2.0\nfiletype xyz\noutput packed_bphen.xyz\nseed {PSEED}\n"
                f"structure bphen_pure.xyz\n  number {NMOL}\n  inside box {lo} {lo} {lo} {hi} {hi} {hi}\nend structure\n")
    print(f"  packmol: {NMOL} BPhen in {L:.2f} A box (rho_target incl. Li set by L)...", flush=True)
    subprocess.run(f"cd {OUT} && {PACKMOL} < pack.inp > packmol.log 2>&1", shell=True)
    if not os.path.exists(f"{OUT}/packed_bphen.xyz"):
        print("  PACKMOL FAILED"); sys.exit(2)

    Ls = open(f"{OUT}/packed_bphen.xyz").read().splitlines(); n = int(Ls[0])
    syms = [l.split()[0] for l in Ls[2:2 + n]]
    xyz = np.array([[float(x) for x in l.split()[1:4]] for l in Ls[2:2 + n]])

    rng = np.random.default_rng(LISEED); Lbox = np.array([L, L, L])
    w = xyz % Lbox
    placed = []
    for thr in (2.4, 2.2, 2.0, 1.8):
        tree = cKDTree(w, boxsize=Lbox); placed = []; tries = 0
        while len(placed) < NLI and tries < NLI * 5000:
            tries += 1
            p = rng.random(3) * Lbox
            if tree.query(p, k=1)[0] < thr: continue
            if placed and cKDTree(np.array(placed), boxsize=Lbox).query(p, k=1)[0] < thr: continue
            placed.append(p)
        if len(placed) >= NLI:
            print(f"  sprayed {NLI} Li at min-dist {thr} A (tries {tries})"); break
    li = np.array(placed[:NLI])

    with open(f"{OUT}/data.lmp", "w") as f:
        f.write(f"loose molecule-first + Li spray (L={L:.2f}, pseed {PSEED}, liseed {LISEED})\n\n")
        f.write(f"{n + len(li)} atoms\n4 atom types\n\n0.0 {L:.5f} xlo xhi\n0.0 {L:.5f} ylo yhi\n0.0 {L:.5f} zlo zhi\n\nMasses\n\n")
        for t in range(1, 5): f.write(f"{t} {S2M[t]}\n")
        f.write("\nAtoms # atomic\n\n"); i = 1
        for s, p in zip(syms, xyz): f.write(f"{i} {E2T[s]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n"); i += 1
        for p in li: f.write(f"{i} 4 {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n"); i += 1

    NA = 6.02214076e23
    mass = sum(S2M[E2T[s]] for s in syms) + len(li) * S2M[4]
    rho = (mass / NA) / (L ** 3 * 1e-24)
    print(f"  data.lmp: {n+len(li)} atoms ({NMOL} BPhen + {len(li)} Li), rho_initial = {rho:.3f} g/cm3")

    if not os.path.exists(f"{OUT}/deployed.pt"): os.symlink(MODEL, f"{OUT}/deployed.pt")
    with open(f"{OUT}/mqa.in", "w") as f:
        f.write(f"""units metal
atom_style atomic
boundary p p p
read_data data.lmp
mass 1 12.011
mass 2 14.007
mass 3 1.008
mass 4 6.941
pair_style hybrid/overlay e3gnn d3 9000 1600 damp_bj pbe
pair_coeff * * e3gnn deployed.pt C N H Li
pair_coeff * * d3 C N H Li
timestep 0.001
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
min_style fire
thermo 200
thermo_style custom step pe fmax press
minimize 1e-4 1e-2 3000 30000
reset_timestep 0
velocity all create 600.0 {VSEED} mom yes rot yes dist gaussian
thermo 1000
thermo_style custom step temp press vol density
thermo_modify flush yes
dump d all custom 5000 dump.lammpstrj id element type x y z
dump_modify d element C N H Li sort id
restart 100000 r.a r.b
fix mq all npt temp 600.0 600.0 0.1 aniso 1.0 1.0 1.0
run 100000
fix mq all npt temp 600.0 300.0 0.1 aniso 1.0 1.0 1.0
run 100000
fix mq all npt temp 300.0 300.0 0.1 aniso 1.0 1.0 1.0
run 100000
unfix mq
write_data bulk_final.lmp
print "DONE_MQA_MFIRST_LOOSE density=$(density) vol=$(vol)"
""")
    print(f"  wrote {OUT}")

if __name__ == "__main__":
    main()
