#!/usr/bin/env python
import json
import os
import sys
import time

import numpy as np
import torch
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cells import CELL, NAME

MODEL = "sevennet_nano/" \
        "checkpoint_7net_nano_5.0.pth"
D3 = dict(cutoff_d3=9000.0, cutoff_d3_cn=1600.0, damping_type="damp_bj", functional_name="pbe")
BOND_HH, BOND_XH, BRIDGE = 1.80, 1.30, 2.6
MASS2EL = {12.011: "C", 14.007: "N", 1.008: "H", 6.941: "Li", 15.999: "O"}
ZOF = {"H": 1, "Li": 3, "C": 6, "N": 7, "O": 8}

def load(fn):
    L = open(fn).read().splitlines()
    i = next(k for k, l in enumerate(L) if l.strip() == "Masses")
    order = []
    for l in L[i + 1:]:
        s = l.split()
        if not s:
            continue
        if not s[0].isdigit():
            break
        order.append(MASS2EL[round(float(s[1]), 3)])
    at = read(fn, format="lammps-data", atom_style="atomic",
              Z_of_type={k + 1: ZOF[e] for k, e in enumerate(order)}, sort_by_id=True)
    at.pbc = True
    j = next(k for k, l in enumerate(L) if l.strip().startswith("Atoms"))
    ids = []
    for l in L[j + 1:]:
        if not l.split():
            continue
        ids.append(int(l.split()[0]))
        if len(ids) == len(at):
            break
    assert sorted(ids) == list(range(1, len(at) + 1)), "atom ids are not 1..N"
    return at, order

def coordination(at):
    el = np.array(at.get_chemical_symbols())
    n = len(at)
    ii, jj, dd = neighbor_list("ijd", at, BRIDGE)

    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b, d in zip(ii, jj, dd):
        if el[a] == "Li" or el[b] == "Li":
            continue
        lim = BOND_XH if (el[a] == "H" or el[b] == "H") else BOND_HH
        if d <= lim:
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb

    out = {}
    for a, b, d in zip(ii, jj, dd):
        if el[a] == "Li" and el[b] == "N" and d <= BRIDGE:
            out.setdefault(a, []).append(find(b))
    rows = []
    for i in np.where(el == "Li")[0]:
        m = out.get(int(i), [])
        rows.append((int(i), len(m), len(set(m))))
    return rows

def main() -> None:
    sp = sys.argv[1]
    fn = CELL[sp]
    out = os.path.join(HERE, "out", sp)
    os.makedirs(out, exist_ok=True)
    tsv = os.path.join(out, "li_bind.tsv")

    at, order = load(fn)
    coord = coordination(at)
    nli = len(coord)
    print(f"  {NAME[sp]} ({sp})  {len(at)} atoms, types {order}, {nli} Li", flush=True)
    print(f"  torch threads {torch.get_num_threads()}  "
          f"device {os.environ.get('NLIB_DEVICE','cpu')}  host {os.uname().nodename}", flush=True)

    from sevenn.calculator import SevenNetD3Calculator
    dev = os.environ.get("NLIB_DEVICE", "cpu")
    calc = SevenNetD3Calculator(MODEL, device=dev, **D3)

    meta = os.path.join(out, "meta.json")
    if os.path.exists(meta):
        M = json.load(open(meta))
        E0, ELI = M["E_cell"], M["E_Li_atom"]
        print(f"  reusing E_cell {E0:.6f}  E_Li {ELI:.6f}", flush=True)
    else:
        t0 = time.time()
        a = at.copy(); a.calc = calc
        E0 = a.get_potential_energy()
        s = Atoms("Li", positions=[[10.0] * 3], cell=[20.0] * 3, pbc=True); s.calc = calc
        ELI = s.get_potential_energy()
        json.dump(dict(species=sp, name=NAME[sp], cell=fn, n_atoms=len(at), n_li=nli,
                       elements=order, E_cell=E0, E_Li_atom=ELI, model=MODEL, d3=D3,
                       bridge_cut=BRIDGE, bond_hh=BOND_HH, bond_xh=BOND_XH),
                  open(meta, "w"), indent=1)
        print(f"  E_cell {E0:.6f} eV   E_Li_atom {ELI:.6f} eV   ({time.time()-t0:.0f} s)",
              flush=True)

    done = set()
    if os.path.exists(tsv):
        for ln in open(tsv):
            if ln.startswith("#"):
                continue
            done.add(int(ln.split()[0]))
        print(f"  resuming: {len(done)}/{nli} already done", flush=True)
    else:
        with open(tsv, "w") as f:
            f.write("# li_index\tlammps_id\tn_N\tn_mol\tE_minus_Li_eV\t"
                    "dE_removal_eV\tbinding_eV\n")

    t00 = time.time()
    for k, (i, nN, nm) in enumerate(coord):
        if i in done:
            continue
        a2 = at.copy()
        del a2[i]
        a2.calc = calc
        t0 = time.time()
        E1 = a2.get_potential_energy()
        with open(tsv, "a") as f:
            f.write(f"{i}\t{i+1}\t{nN}\t{nm}\t{E1:.6f}\t{E0-E1:.6f}\t{E0-E1-ELI:.6f}\n")
        if k % 10 == 0 or k == nli - 1:
            el = time.time() - t00
            print(f"  [{k+1:3d}/{nli}] Li {i} nN={nN} nmol={nm} "
                  f"binding {E0-E1-ELI:+.3f} eV  ({time.time()-t0:.0f} s/SP, "
                  f"{el/60:.0f} min elapsed)", flush=True)
    print(f"  DONE {sp} in {(time.time()-t00)/60:.0f} min", flush=True)

if __name__ == "__main__":
    main()
