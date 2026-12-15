#!/usr/bin/env python
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--m4-sample", type=int, default=3)
ap.add_argument("--eps", type=float, required=True,
                help="CPCM epsilon of this host (cpcm_epsilon.csv)")
ap.add_argument("--max-atoms", type=int, default=700,
                help="complexes larger than this are skipped here and split by fragment_overcap.py")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)

HEAD = ("! {ks} B3LYP 6-31G* def2/J RIJCOSX TightSCF CPCM\n"
        "%cpcm epsilon {eps} refrac 1.4 end\n"
        "%pal nprocs {np} end\n"
        "%scf maxiter 300 end\n"
        "%maxcore 3000\n")
JOB = """#!/bin/bash
#SBATCH --job-name=q{tag}
#SBATCH --nodes=1
#SBATCH --ntasks={np}
#SBATCH --time=12:00:00
#SBATCH --output=%j.out
#SBATCH --error=%j.err
export PATH=${{MPI_DIR}}/bin:$PATH
export LD_LIBRARY_PATH=${{MPI_DIR}}/lib:${{ORCA_DIR}}:$LD_LIBRARY_PATH
cd {d}
SCRATCH_ROOT="${{TMPDIR:-/tmp}}/orca_${{SLURM_JOB_ID:-$$}}"
mkdir -p "$SCRATCH_ROOT"; export TMPDIR="$SCRATCH_ROOT"
trap 'rm -rf "$SCRATCH_ROOT"' EXIT
workdir="$PWD"; scr=$(mktemp -d "$SCRATCH_ROOT/step.XXXXXX")
find "$workdir" -maxdepth 1 -type f -exec cp -p {{}} "$scr"/ \;
cd "$scr"
orca complex.inp >& complex.out
rc=$?
cp -p complex.out "$workdir"/
shopt -s nullglob; for f in *.gbw *.property.txt; do cp -p "$f" "$workdir"/; done; shopt -u nullglob
cd "$workdir"; rm -rf "$scr"; exit $rc
"""

def ranks(n):
    return 8 if n < 120 else (16 if n < 220 else 28)

made = []; skipped = []
dirs = sorted(d for d in os.listdir(A.root) if d.startswith("cplx_"))
n1 = 0
for d in dirs:
    meta = json.load(open(f"{A.root}/{d}/meta.json"))
    nli = meta["n_li"]
    if nli == 0:
        continue
    xyz = open(f"{A.root}/{d}/structure.xyz").read().splitlines()
    body = [l for l in xyz[2:] if l.strip()]
    host = [l for l in body if l.split()[0] != "Li"]
    assert len(body) - len(host) == nli, f"{d}: {len(body)-len(host)} Li in xyz vs {nli} in meta"
    mults = [2, 4] if nli % 2 else [1, 3]
    if nli == 1:
        n1 += 1
        if n1 > A.m4_sample:
            mults = [2]
    if len(body) > A.max_atoms:
        skipped.append((d, len(body)));  continue
    for tag, atoms, ms in ((d, body, mults),):
        for m in ms:
            t = f"{tag}_m{m}"
            dd = f"{A.out}/{t}"
            os.makedirs(dd, exist_ok=True)
            np_ = ranks(len(atoms))
            with open(f"{dd}/complex.inp", "w") as fh:
                fh.write(f"# {A.root.rstrip('/').split('/')[-1]} {tag}: {meta['n_mol']} molecules, "
                         f"{0 if 'hostref' in tag else nli} Li, {len(atoms)} atoms\n"
                         f"# Geometry as sampled from the MQA cell, NOT relaxed.\n")
                fh.write(HEAD.format(ks="RKS" if m == 1 else "UKS", np=np_, eps=f"{A.eps:.4f}"))
                fh.write(f"* xyz 0 {m}\n" + "\n".join(atoms) + "\n*\n")
            open(f"{dd}/job.sh", "w").write(JOB.format(tag=t, d=os.path.abspath(dd), np=np_))
            os.chmod(f"{dd}/job.sh", 0o775)
            made.append((t, len(atoms), np_, m))
print(f"{len(made)} jobs; skipped {len(skipped)} over {A.max_atoms} atoms: {skipped}")
from collections import Counter
print("ranks used:", dict(Counter(x[2] for x in made)))
