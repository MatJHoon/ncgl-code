#!/usr/bin/env python3
"""Stage 3: 40 simulated films -> 10, the two highest kMC electron mobilities in each EA window.

Usage: python stage3_select_10.py [--out stage3_40_to_10.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ncgl-data')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--forty', default=os.path.join(DATA, '4_candidates', 'stage2_400_to_40', 'stage2_40.csv'))
    ap.add_argument('--labels', default=os.path.join(DATA, '7_film_transport', 'tables', 'molecules_40.csv'))
    ap.add_argument('--kmc', default=os.path.join(DATA, '7_film_transport', 'kmc', 'kmc_mu.csv'))
    ap.add_argument('--out', default='stage3_40_to_10.csv')
    a = ap.parse_args()

    d = pd.read_csv(a.forty).merge(pd.read_csv(a.labels), on='smiles', validate='1:1')
    mu = pd.read_csv(a.kmc).set_index('cell').mu_zz
    d['log10_mu_zz'] = np.log10(d.ea_label.map(mu).abs())
    q = d.sort_values('log10_mu_zz', ascending=False).groupby('bin', sort=False).head(2)
    q = q.sort_values(['bin', 'log10_mu_zz'], ascending=[True, False])
    print(q[['ea_label', 'bin', 'log10_mu_zz']].to_string(index=False))
    q.to_csv(a.out, index=False)
    print(f'{len(q)} -> {a.out}')


if __name__ == '__main__':
    main()
