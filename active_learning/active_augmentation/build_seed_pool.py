#!/usr/bin/env python3
"""Seed pool for active augmentation: predictions restricted to the given pool generations.

Usage: python build_seed_pool.py --pred P1.csv [P2.csv ...] --pool POOL.csv --generations G ... --out seed_pool.csv
"""
import argparse

import pandas as pd

COLS = ['smiles', 'Pred IE', 'Pred EA', 'Pred Score', 'Score uncertainty']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', nargs='+', required=True)
    ap.add_argument('--pool', required=True, help='pool table with columns smiles, generation')
    ap.add_argument('--generations', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    p = pd.read_csv(a.pool)
    allowed = set(p.loc[p['generation'].isin(a.generations), 'smiles'])
    d = pd.concat([pd.read_csv(f, usecols=COLS) for f in a.pred], ignore_index=True)
    n0 = len(d)
    d = d[d['smiles'].isin(allowed)].drop_duplicates('smiles').reset_index(drop=True)
    print(f'predictions {n0:,} -> pool {len(d):,} (generations {a.generations}, {len(allowed):,})')
    d.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
