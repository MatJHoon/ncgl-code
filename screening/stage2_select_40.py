#!/usr/bin/env python3
"""Stage 2: 400 DFT-validated candidates -> 40 for film simulation.

Keeps candidates with DFT IE - EA > 3.2 eV and EA >= 1.5 eV and at most two N atoms in any
fused-ring system, assigns them to EA windows by their DFT EA, and takes the highest DFT Score
in each window (5, 5, 5, 5 and 20 molecules).

Usage: python stage2_select_40.py [--dft candidates_400_dft.csv] [--out stage2_40.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ncgl-data')
BINS = [(1.5, 1.6), (1.6, 1.7), (1.7, 1.8), (1.8, 1.9), (1.9, np.inf)]
NQ = [5, 5, 5, 5, 20]


def blab(lo, hi):
    return f'[{lo}, {hi})' if np.isfinite(hi) else f'[{lo}, inf)'


def max_n_per_ring_system(smi):
    m = Chem.MolFromSmiles(smi)
    groups = []
    for r in m.GetRingInfo().AtomRings():
        r = set(r)
        for g in [g for g in groups if g & r]:
            groups.remove(g)
            r |= g
        groups.append(r)
    return max((sum(m.GetAtomWithIdx(i).GetSymbol() == 'N' for i in g) for g in groups), default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dft', default=os.path.join(DATA, '4_candidates', 'dft_validation',
                                                  'candidates_400_dft.csv'))
    ap.add_argument('--out', default='stage2_40.csv')
    a = ap.parse_args()

    d = pd.read_csv(a.dft)
    d['maxSysN'] = [max_n_per_ring_system(s) for s in d.smiles]
    d['nN'] = [sum(x.GetSymbol() == 'N' for x in Chem.MolFromSmiles(s).GetAtoms()) for s in d.smiles]
    d['bin'] = pd.NA
    for lo, hi in BINS:
        d.loc[(d.EA_dft >= lo) & (d.EA_dft < hi), 'bin'] = blab(lo, hi)
    ok = d[(d.gap > 3.2) & (d.EA_dft >= 1.5) & (d.maxSysN <= 2)]
    print(f'{len(d)} candidates, {len(ok)} pass IE-EA, EA and ring-N rules')
    q = pd.concat([ok[ok.bin == blab(*b)].nlargest(n, 'Score') for b, n in zip(BINS, NQ)])
    for b, n in zip(BINS, NQ):
        print(f'  {blab(*b):<12} {int((q.bin == blab(*b)).sum())}/{n}')
    q.to_csv(a.out, index=False)
    print(f'{len(q)} -> {a.out}')


if __name__ == '__main__':
    main()
