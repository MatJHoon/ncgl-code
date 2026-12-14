import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
RGCN = os.environ.get('RGCN_DIR', os.path.join(HERE, '..', '..', '..', 'rgcn'))
sys.path.insert(0, RGCN)
from step.generate import generation
from step.utils import gen_sub

GAP_MIN = 3.2
EA_MIN = 1.9
GEN_RATIO = 0.10
N_GEN = {'high': 2500, 'g_gen': 1000, 'sub_gen': 1000, 'rand': 500}
FP_BITS = 2048
SEED = 0

GEN_CFG = {'max_ring': 3, 'max_chain': -1, 'sub': True, 'exc': True,
           'planar': True}

def log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)

def morgan(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(
        m, 2, nBits=FP_BITS)

def read_smiles(path):
    if path.endswith('.smi'):
        return set(open(path).read().split())
    return set(pd.read_csv(path, usecols=['smiles'])['smiles'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True,
                    help='cycle-0 model predictions over the initial pool')
    ap.add_argument('--known', nargs='*', default=[],
                    help='further molecules (csv or smi) that products must not duplicate')
    ap.add_argument('--out-dir', default='.')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.RandomState(SEED)

    log(f'reading {a.pred}')
    pool = pd.read_csv(a.pred)
    gap = pool['Pred IE'] - pool['Pred EA']
    surv = pool[(gap > GAP_MIN) & (pool['Pred EA'] >= EA_MIN)]
    surv = surv.sort_values('Pred Score', ascending=False).reset_index(drop=True)
    n_top = int(len(surv) * GEN_RATIO)
    gen_pool = surv[:n_top].reset_index(drop=True)
    log(f'EA>={EA_MIN} & IE-EA>{GAP_MIN}: {len(surv)} survivors '
        f'-> seed pool (top {GEN_RATIO:.0%}) = {len(gen_pool)}')
    if sum(N_GEN.values()) > len(gen_pool):
        sys.exit(f'seed budget {sum(N_GEN.values())} exceeds pool {len(gen_pool)}')

    chosen = {}

    high = gen_pool[:N_GEN['high']]
    chosen['high'] = high
    rest = gen_pool.drop(high.index)
    log(f'high      : {len(high)}')

    log(f'fingerprinting {len(rest)} candidates for G-score')
    fps, idx_ok = [], []
    for i, smi in zip(rest.index, rest['smiles']):
        fp = morgan(smi)
        if fp is not None:
            fps.append(fp); idx_ok.append(i)
    log(f'  {len(fps)} valid fingerprints; computing mean similarity')
    mean_sim = np.empty(len(fps))
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        mean_sim[i] = (np.sum(sims) - 1.0) / (len(fps) - 1)
        if i % 2000 == 0:
            log(f'  similarity {i}/{len(fps)}')
    div = pd.DataFrame({'idx': idx_ok, 'mean_sim': mean_sim})
    div = div.sort_values('mean_sim')
    g_idx = div['idx'][:N_GEN['g_gen']].tolist()
    chosen['g_gen'] = rest.loc[g_idx]
    rest = rest.drop(g_idx)
    log(f'g_gen     : {len(g_idx)}  (mean_sim '
        f'{div["mean_sim"].iloc[0]:.3f}..{div["mean_sim"].iloc[len(g_idx)-1]:.3f})')
    pd.DataFrame({'smiles': gen_pool.loc[idx_ok, 'smiles'].values,
                  'mean_sim': mean_sim}).to_csv(
        f'{a.out_dir}/similarity_ea1.9.csv', index=False)

    sub_rows = []
    for i, smi in zip(rest.index, rest['smiles']):
        m = Chem.MolFromSmiles(smi)
        if m is not None and m.HasSubstructMatch(gen_sub[0]):
            sub_rows.append(i)
            if len(sub_rows) >= N_GEN['sub_gen']:
                break
    chosen['sub_gen'] = rest.loc[sub_rows]
    rest = rest.drop(sub_rows)
    short = N_GEN['sub_gen'] - len(sub_rows)
    log(f'sub_gen   : {len(sub_rows)}' + (f'  (short by {short}, rolls into rand)'
                                          if short > 0 else ''))

    n_rand = N_GEN['rand'] + max(0, short)
    rand_idx = rng.choice(rest.index.values, size=min(n_rand, len(rest)),
                          replace=False)
    chosen['rand'] = rest.loc[rand_idx]
    log(f'rand      : {len(rand_idx)}')

    final = pd.concat([df.assign(**{'Generates from': k})
                       for k, df in chosen.items()], ignore_index=True)
    final.to_csv(f'{a.out_dir}/generation_ea1.9.csv', index=False)
    log(f'seed total: {len(final)}  -> generation_ea1.9.csv')

    log('loading existing pool for de-duplication')
    redundant = set(pool['smiles'])
    for f in a.known:
        redundant |= read_smiles(f)
    log(f'  {len(redundant)} known molecules')

    log('applying generation rules')
    smiles_out, origin_out = [], []
    t0 = time.time()
    for n, (smi, org) in enumerate(zip(final['smiles'],
                                       final['Generates from'])):
        prods, orgs = generation(smi, GEN_CFG, redundant, org)
        for p, o in zip(prods, orgs):
            if p not in redundant:
                redundant.add(p)
                smiles_out.append(p)
                origin_out.append(o)
        if n % 250 == 0:
            log(f'  seed {n}/{len(final)}  products so far {len(smiles_out)}'
                f'  ({time.time()-t0:.0f}s)')

    out = pd.DataFrame({'smiles': smiles_out,
                        'cluster number': 'stageB_ea1.9',
                        'center': origin_out})
    out.to_csv(f'{a.out_dir}/generated_ea1.9.csv', index=False)
    log(f'generated {len(out)} unique new molecules -> generated_ea1.9.csv')
    log(f'  per seed: {len(out)/len(final):.2f}')
    log('  origin breakdown:')
    for k, v in out['center'].value_counts().items():
        log(f'    {k}: {v}')

if __name__ == '__main__':
    main()
