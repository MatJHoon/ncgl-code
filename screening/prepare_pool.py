#!/usr/bin/env python3
"""Screening pool for stage 1: final-model predictions of the final pool, restricted to the
design space and the property windows, with the synthetic accessibility (SA) score.

Kept: molecules that satisfy the generation rules of rgcn/config.yaml (check_mol),
predicted IE - EA > 3.2 eV and predicted EA >= 1.5 eV. `source` is the pool generation
(initial, AA1, AA2, AA3).

Usage: python prepare_pool.py --pred PRED.csv [--pool pool_1728968.csv] [--procs N] [--out pool_screening.csv]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RGCN = os.environ.get('RGCN_DIR', os.path.join(HERE, '..', 'rgcn'))
DATA = os.path.join(HERE, '..', '..', 'ncgl-data')
GAP, EA_MIN = 3.2, 1.5


def _init():
    global check_mol, Chem, sascorer, CFG
    sys.path.insert(0, RGCN)
    from step.generate import check_mol
    from rdkit import Chem, RDLogger
    from rdkit.Chem import RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
    RDLogger.DisableLog('rdApp.*')
    cfg = yaml.safe_load(open(os.path.join(RGCN, 'config.yaml')))
    CFG = {k: cfg[k] for k in ('max_ring', 'max_chain', 'sub', 'exc', 'planar')}


def _design_ok(smi):
    m = Chem.MolFromSmiles(smi)
    return False if m is None else bool(check_mol(m, CFG))


def _sa(smi):
    m = Chem.MolFromSmiles(smi)
    return np.nan if m is None else float(sascorer.calculateScore(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', nargs='+', required=True)
    ap.add_argument('--pool', default=os.path.join(DATA, '3_models', 'aa_pools', 'pool_1728968.csv'))
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default='pool_screening.csv')
    a = ap.parse_args()

    d = pd.concat([pd.read_csv(f) for f in a.pred], ignore_index=True).drop_duplicates('smiles')
    gen = pd.read_csv(a.pool).set_index('smiles')['generation'].str.split('_').str[0]
    d = d[d.smiles.isin(gen.index)].reset_index(drop=True)
    d = d.drop(columns=[c for c in ('Num', 'Reorganization energy', 'IE', 'EA',
                            'Li gap state energy level') if c in d])
    d = d[((d['Pred IE'] - d['Pred EA']) > GAP) & (d['Pred EA'] >= EA_MIN)].reset_index(drop=True)
    with Pool(a.procs, initializer=_init) as p:
        ok = p.map(_design_ok, d.smiles.tolist(), chunksize=500)
        d = d[np.array(ok)].reset_index(drop=True)
        d.insert(1, 'SA', p.map(_sa, d.smiles.tolist(), chunksize=500))
    d['source'] = d.smiles.map(gen).to_numpy()
    print(f'{len(d):,} molecules: {dict(d.source.value_counts())}')
    d.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
