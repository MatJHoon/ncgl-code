#!/usr/bin/env python3
"""Stage 1: screening pool -> 400 candidates for DFT validation.

Molecules with SA <= 3.2 are assigned to predicted-EA windows. Within each window the
candidates are visited in order of predicted Score, and a molecule is taken unless its
Morgan-fingerprint Tanimoto similarity to an already taken candidate is >= 0.7, until
50, 50, 50, 50 and 200 molecules are chosen.

Usage: python stage1_select_400.py --pool pool_screening.csv [--out stage1_400.csv]
"""
import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
BINS = [(1.5, 1.6), (1.6, 1.7), (1.7, 1.8), (1.8, 1.9), (1.9, np.inf)]
NQ = [50, 50, 50, 50, 200]


def blab(lo, hi):
    return f'[{lo}, {hi})' if np.isfinite(hi) else f'[{lo}, inf)'


def FP(s):
    m = Chem.MolFromSmiles(s)
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True, help='output of prepare_pool.py')
    ap.add_argument('--sa-max', type=float, default=3.2)
    ap.add_argument('--tanimoto', type=float, default=0.7)
    ap.add_argument('--pool-mult', type=int, default=400)
    ap.add_argument('--out', default='stage1_400.csv')
    a = ap.parse_args()

    d = pd.read_csv(a.pool).drop_duplicates('smiles')
    d = d[d.SA <= a.sa_max].reset_index(drop=True)
    d['EA_bin'] = pd.NA
    for lo, hi in BINS:
        d.loc[(d['Pred EA'] >= lo) & (d['Pred EA'] < hi), 'EA_bin'] = blab(lo, hi)
    d = d[d.EA_bin.notna()].reset_index(drop=True)
    print(f'pool {len(d):,} (SA <= {a.sa_max}): {dict(d.source.value_counts())}')

    left = {blab(*b): n for b, n in zip(BINS, NQ)}
    work = pd.concat([d[d.EA_bin == blab(*b)].nlargest(n * a.pool_mult, 'Pred Score')
                      for b, n in zip(BINS, NQ)], ignore_index=True)
    work = work.sort_values('Pred Score', ascending=False)
    seen, picks = [], []
    for _, r in work.iterrows():
        if left[r.EA_bin] <= 0:
            continue
        f = FP(r.smiles)
        if f is None:
            continue
        if seen and max(DataStructs.BulkTanimotoSimilarity(f, seen)) >= a.tanimoto:
            continue
        picks.append(r)
        seen.append(f)
        left[r.EA_bin] -= 1
        if not any(v > 0 for v in left.values()):
            break
    if any(v > 0 for v in left.values()):
        print(f'quota not filled {left}: increase --pool-mult')
    q = pd.DataFrame(picks)
    q.to_csv(a.out, index=False)
    print(f'{len(q)} -> {a.out}')


if __name__ == '__main__':
    main()
