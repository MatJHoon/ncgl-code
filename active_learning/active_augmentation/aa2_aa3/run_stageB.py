import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from yaml.loader import SafeLoader
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
RGCN = os.environ.get('RGCN_DIR', os.path.join(HERE, '..', '..', '..', 'rgcn'))
sys.path.insert(0, RGCN)
from step.generate import generation
from step.utils import gen_sub

FP_BITS = 2048

def log(m):
    print(f'[{time.strftime("%F %T")}] {m}', flush=True)

def morgan(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(
        m, 2, nBits=FP_BITS)

def parse_group(s):
    lo, hi, n = s.split(':')
    return float(lo), (np.inf if hi in ('inf', 'Inf') else float(hi)), int(n)

def pick_seeds(cand, n_gen, rng, tag):
    chosen = {}
    high = cand[:n_gen['high']]
    chosen['high'] = high
    rest = cand.drop(high.index)
    log(f'  [{tag}] high {len(high)}')

    fps, idx_ok = [], []
    for i, smi in zip(rest.index, rest['smiles']):
        fp = morgan(smi)
        if fp is not None:
            fps.append(fp)
            idx_ok.append(i)
    mean_sim = np.empty(len(fps))
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        mean_sim[i] = (np.sum(sims) - 1.0) / max(1, len(fps) - 1)
    div = pd.DataFrame({'idx': idx_ok, 'mean_sim': mean_sim}).sort_values('mean_sim')
    g_idx = div['idx'][:n_gen['g_gen']].tolist()
    chosen['g_gen'] = rest.loc[g_idx]
    rest = rest.drop(g_idx)
    log(f'  [{tag}] g_gen {len(g_idx)}')

    sub_rows = []
    for i, smi in zip(rest.index, rest['smiles']):
        m = Chem.MolFromSmiles(smi)
        if m is not None and m.HasSubstructMatch(gen_sub[0]):
            sub_rows.append(i)
            if len(sub_rows) >= n_gen['sub_gen']:
                break
    chosen['sub_gen'] = rest.loc[sub_rows]
    rest = rest.drop(sub_rows)
    short = n_gen['sub_gen'] - len(sub_rows)
    log(f'  [{tag}] sub_gen {len(sub_rows)}' +
        (f' (short {short} -> rand)' if short > 0 else ''))

    n_rand = n_gen['rand'] + max(0, short)
    ridx = rng.choice(rest.index.values, size=min(n_rand, len(rest)),
                      replace=False)
    chosen['rand'] = rest.loc[ridx]
    log(f'  [{tag}] rand {len(ridx)}')

    return pd.concat([d.assign(**{'Generates from': k})
                      for k, d in chosen.items()], ignore_index=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scored', nargs='+', required=True,
                    help='scored pool inference CSV(s); globs allowed')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--group', action='append', default=None,
                    help='lo:hi:n_seeds, repeatable (default 1.5:1.9:5000 and 1.9:inf:5000)')
    ap.add_argument('--gap', type=float, default=3.2)
    ap.add_argument('--gen-ratio', type=float, default=0.10)
    ap.add_argument('--n-gen', default='2500,1000,1000,500',
                    help='high,g_gen,sub_gen,rand per group')
    ap.add_argument('--stratify', dest='stratify', action='store_true',
                    default=True,
                    help='split each group evenly over its 0.1-wide sub-bins (default)')
    ap.add_argument('--no-stratify', dest='stratify', action='store_false')
    ap.add_argument('--exclude-labelled', default=None,
                    help='directory with train/valid/test.csv whose molecules '
                         'must not be used as seeds')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.RandomState(a.seed)
    groups = [parse_group(g) for g in (a.group or ['1.5:1.9:5000', '1.9:inf:5000'])]
    hi_, gg, sg, rd = [int(x) for x in a.n_gen.split(',')]

    with open(os.path.join(RGCN, 'config.yaml')) as f:
        cfg = yaml.load(f, Loader=SafeLoader)
    GEN_CFG = {k: cfg[k] for k in ('max_ring', 'max_chain', 'sub', 'exc', 'planar')}
    log(f'generation filters: {GEN_CFG} '
        f'(fused-ring limit {GEN_CFG["max_ring"]*4+2} atoms)')

    files = []
    for p in a.scored:
        files.extend(sorted(glob.glob(p)))
    if not files:
        raise SystemExit(f'no scored CSV matched {a.scored}')
    pool = pd.concat([pd.read_csv(f, usecols=['smiles', 'Pred IE', 'Pred EA',
                                              'Pred Score'])
                      for f in files], ignore_index=True)
    pool = pool.drop_duplicates('smiles')
    log(f'scored pool: {len(pool)} from {len(files)} file(s)')

    redundant = set(pool['smiles'])
    surv = pool[(pool['Pred IE'] - pool['Pred EA']) > a.gap]
    log(f'after IE-EA>{a.gap}: {len(surv)}')

    if a.exclude_labelled:
        lab = set()
        for f in ['train.csv', 'valid.csv', 'test.csv']:
            p = os.path.join(a.exclude_labelled, f)
            if os.path.exists(p):
                lab |= set(pd.read_csv(p, usecols=['smiles'])['smiles'])
        n0 = len(surv)
        surv = surv[~surv['smiles'].isin(lab)]
        log(f'excluded already-labelled seeds: {n0 - len(surv)} ({len(lab)} known)')

    all_seeds = []
    for lo, hi, n_seed in groups:
        gtag = f'EA[{lo},{hi})'
        if a.stratify and np.isfinite(hi):
            edges = np.round(np.arange(lo, hi + 1e-9, 0.1), 3)
            windows = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
        else:
            windows = [(lo, hi)]
        per = n_seed // len(windows)
        scale = per / (hi_ + gg + sg + rd)
        n_gen = {'high': int(hi_ * scale), 'g_gen': int(gg * scale),
                 'sub_gen': int(sg * scale), 'rand': int(rd * scale)}
        log(f'{gtag}: {len(windows)} window(s), {per} seeds each, n_gen={n_gen}')

        for wlo, whi in windows:
            m = (surv['Pred EA'] >= wlo) & (surv['Pred EA'] < whi)
            w = surv[m].sort_values('Pred Score', ascending=False).reset_index(drop=True)
            n_top = int(len(w) * a.gen_ratio)
            cand = w[:n_top]
            tag = f'{wlo}-{whi}'
            log(f'  [{tag}] survivors {len(w)} -> candidates {n_top}')
            if sum(n_gen.values()) > len(cand):
                raise SystemExit(f'[{tag}] seed budget {sum(n_gen.values())} '
                                 f'exceeds candidate pool {len(cand)}; '
                                 f'raise --gen-ratio')
            s = pick_seeds(cand, n_gen, rng, tag)
            s['EA_window'] = tag
            s['EA_group'] = gtag
            all_seeds.append(s)

    seeds = pd.concat(all_seeds, ignore_index=True)
    seeds.to_csv(f'{a.out_dir}/seeds.csv', index=False)
    log(f'total seeds {len(seeds)} -> {a.out_dir}/seeds.csv')

    log('applying generation rules')

    out_smi, out_org, out_win = [], [], []
    t0 = time.time()
    n_done = [0]

    def run_seed(smi, org, win):
        prods, orgs = generation(smi, GEN_CFG, redundant, org)
        gained = 0
        for p, o in zip(prods, orgs):
            if p not in redundant:
                redundant.add(p)
                out_smi.append(p)
                out_org.append(o)
                out_win.append(win)
                gained += 1
        n_done[0] += 1
        if n_done[0] % 500 == 0:
            log(f'  seed {n_done[0]}  products {len(out_smi)}  '
                f'({time.time()-t0:.0f}s)')
        return gained

    dead = {}
    for smi, org, win in zip(seeds['smiles'], seeds['Generates from'],
                             seeds['EA_window']):
        if run_seed(smi, org, win) == 0:
            dead[(win, org)] = dead.get((win, org), 0) + 1

    if dead:
        log(f'{sum(dead.values())} seeds without new products')


    out = pd.DataFrame({'smiles': out_smi, 'cluster number': 'stageB',
                        'center': out_org, 'seed_EA_window': out_win})
    out.to_csv(f'{a.out_dir}/generated.csv', index=False)
    log(f'generated {len(out)} unique molecules -> {a.out_dir}/generated.csv')
    log(f'  per seed {len(out)/len(seeds):.2f}')
    for k, v in out['center'].value_counts().items():
        log(f'    {k}: {v}')
    log('  by seed EA window:')
    for k, v in out['seed_EA_window'].value_counts().sort_index().items():
        log(f'    {k}: {v}')

if __name__ == '__main__':
    main()
