#!/usr/bin/env python3
"""AL query selection of one active-learning cycle (400 molecules).

The candidate pool is the concatenation of --pred files (RGCN predictions of the current
cycle's model, written by run_model.py), optionally restricted to the pool generations
given by --generations (column `generation` of --pool), de-duplicated, and stripped of
molecules already labelled (--labelled).
Molecules with IE - EA <= 3.2 eV are removed. In each predicted-EA bin the top 10 % by
Score form the survivor set S >= S0; the query takes the n_q highest UCB = S + alpha*sigma,
with alpha tuned so that at least n_q/3 picks lie below S0.

Usage:
  python select_query.py --pred P1.csv [P2.csv ...] [--pool POOL.csv --generations G ...]
                         [--labelled DIR] --out selection.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

GAP = 3.2
TOP_SCORE_FRAC = 0.10
BINS = [(1.5, 1.6), (1.6, 1.7), (1.7, 1.8), (1.8, 1.9), (1.9, np.inf)]
NQ = [50, 50, 50, 50, 200]
COLS = ['smiles', 'Pred IE', 'Pred EA', 'Pred Score', 'Score uncertainty']


def read_smiles(path):
    return set(pd.read_csv(path, usecols=['smiles'])['smiles'])


def autotune_alpha(S, sig, surv, n_query, target_red):
    a = 5.0
    for a in np.arange(5.0, 30.01, 0.5):
        idx = np.argsort(S + a * sig)[::-1][:n_query]
        sel = np.zeros(len(S), bool)
        sel[idx] = True
        if (sel & ~surv).sum() >= target_red:
            return a
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', nargs='+', required=True)
    ap.add_argument('--pool', help='pool table with columns smiles, generation')
    ap.add_argument('--generations', nargs='*', default=[])
    ap.add_argument('--labelled')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    pool = pd.concat([pd.read_csv(f, usecols=COLS) for f in a.pred], ignore_index=True)
    print(f'predictions: {len(pool):,}')
    if a.generations:
        p = pd.read_csv(a.pool)
        allowed = set(p.loc[p['generation'].isin(a.generations), 'smiles'])
        pool = pool[pool['smiles'].isin(allowed)].reset_index(drop=True)
        print(f'in generations {a.generations} ({len(allowed):,}): {len(pool):,}')
    pool = pool.drop_duplicates('smiles').reset_index(drop=True)
    if a.labelled:
        lab = set()
        for f in ('train.csv', 'valid.csv', 'test.csv'):
            p = os.path.join(a.labelled, f)
            if os.path.exists(p):
                lab |= read_smiles(p)
        pool = pool[~pool['smiles'].isin(lab)].reset_index(drop=True)
    print(f'unlabelled pool: {len(pool):,}')
    pool = pool[(pool['Pred IE'] - pool['Pred EA']) > GAP].reset_index(drop=True)
    print(f'IE - EA > {GAP}: {len(pool):,}')

    ea = pool['Pred EA'].to_numpy()
    rows = []
    for (lo, hi), n_query in zip(BINS, NQ):
        sub = pool[(ea >= lo) & (ea < hi)].reset_index(drop=True)
        lab = f'[{lo}, {hi})' if np.isfinite(hi) else f'[{lo}, inf)'
        S = sub['Pred Score'].to_numpy()
        sig = sub['Score uncertainty'].to_numpy()
        n_top = max(1, int(round(len(sub) * TOP_SCORE_FRAC)))
        surv = S >= np.sort(S)[::-1][n_top - 1]
        alpha = autotune_alpha(S, sig, surv, n_query, int(np.ceil(n_query / 3)))
        sidx = np.argsort(S + alpha * sig)[::-1][:n_query]
        s = sub.iloc[sidx].copy()
        s['EA_bin'] = lab
        s['region'] = np.where(surv[sidx], 'high_score', 'outside_high_score')
        rows.append(s)
        print(f'{lab}: n={len(sub):,} alpha={alpha:.1f} picks={len(s)}')
    q = pd.concat(rows, ignore_index=True)
    q.to_csv(a.out, index=False)
    print(f'{len(q)} molecules -> {a.out}')


if __name__ == '__main__':
    main()
