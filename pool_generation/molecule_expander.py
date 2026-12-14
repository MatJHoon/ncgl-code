#!/usr/bin/env python3

import argparse
import glob
import os

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

SEED_SMILES   = 'c1cc2ccc3cccnc3c2nc1'
ITER_DIR      = '{n}'
ITER_FILE     = '{n}/iter_{n}.smi'
ITER_ALL_FILE = '{n}/iter_{n}_all.smi'
TOTAL_FILE    = 'total.smi'

forward_rxn = [
    AllChem.ReactionFromSmarts('[ch&r6,CH&r5:1]>>[#6:1](-[c]1[ch]ccc[ch]1)'),

    AllChem.ReactionFromSmarts('[ch&r6:0]>>[nr6:0]'),

    AllChem.ReactionFromSmarts('[cH&r6:1][cH&r6:2]>>[c:1]2cccc[c:2]2'),

    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[c:7][c:8][c:9]1[c:10][c:11][c:12]'
                               '[ch:13][c:14]12>>c1c[c:2]2[c:3][c:4]'
                               '[c:5][c:6]3[c:7][c:8][c:9]4[c:10][c:11]'
                               '[c:12][c:13]1[c:14]4[c:1]32'),

    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[c&!h:7][ch][c:9]1[c:10][c:11][c:12]'
                               '[ch:13][c:14]12>>[c:4]1[c:3][c:2][c:1]2'
                               '[c:6]([c:5]1)[#7:7][c:9]1[c:10][c:11]'
                               '[c:12][c:13][c:14]12'),

    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[ch:7][ch][c:9]1[c:10][c:11][c:12][ch:13]'
                               '[c:14]12>>[c:4]1[c:3][c:2][c:1]2[c:6]'
                               '([c:5]1)[#8:7][c:9]1[c:10][c:11]'
                               '[c:12][c:13][c:14]12'),

    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[ch:7][ch][c:9]1[c:10][c:11][c:12][ch:13]'
                               '[c:14]12>>[c:4]1[c:3][c:2][c:1]2[c:6]'
                               '([c:5]1)[#16:7][c:9]1[c:10][c:11][c:12]'
                               '[c:13][c:14]12'),
]

_PHEN_SMARTS = Chem.MolFromSmarts(
    '[c&R1&r6&H:4]1[c&R1&r6:3][n&R1&r6&!H:2][c&R2&r6:1]2'
    '[c&R2&r6:6]([c&R1&r6:5]1)[c&R1&r6:7][c&R1&r6:8]'
    '[c&R2&r6:9]1[c&R1&r6:10][c&R1&r6&H:11][c&R1&r6:12]'
    '[n&R1&r6&!H:13][c&R2&r6:14]12'
)

def has_phen(mol) -> bool:
    return mol.HasSubstructMatch(_PHEN_SMARTS)

def canonicalize(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return None

def read_smiles_file(path: str) -> set:
    canon_set = set()
    with open(path) as fh:
        for line in fh:
            smi = line.strip().split()[0] if line.strip() else ''
            if not smi or smi.startswith('#'):
                continue
            canon = canonicalize(smi)
            if canon:
                canon_set.add(canon)
    return canon_set

def write_smiles_file(path: str, smiles_set: set, header: str = ''):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        if header:
            fh.write(f'# {header}\n')
        for smi in sorted(smiles_set):
            fh.write(smi + '\n')

def append_smiles_file(path: str, smiles_set: set, header: str = ''):
    with open(path, 'a') as fh:
        if header:
            fh.write(f'# {header}\n')
        for smi in sorted(smiles_set):
            fh.write(smi + '\n')

def get_current_iteration(base_dir: str) -> int:
    pattern = os.path.join(base_dir, '*/iter_*.smi')
    existing = glob.glob(pattern)
    if not existing:
        return 0
    nums = []
    for f in existing:
        folder = os.path.basename(os.path.dirname(f))
        if folder.isdigit():
            nums.append(int(folder))
    return max(nums) + 1 if nums else 0

def run_reactions_and_dedup(mols: list) -> set:
    products: set[str] = set()
    n_invalid = 0

    for mol in mols:
        for rxn in forward_rxn:
            try:
                raw_products = rxn.RunReactants((mol,))
            except Exception:
                continue
            for product_tuple in raw_products:
                for product_mol in product_tuple:
                    try:
                        smi   = Chem.MolToSmiles(product_mol, isomericSmiles=True)
                        canon = canonicalize(smi)
                        if canon:
                            products.add(canon)
                        else:
                            n_invalid += 1
                    except Exception:
                        n_invalid += 1

    if n_invalid:
        print(f'  [WARN] {n_invalid} reaction products could not be canonicalised '
              f'and were dropped.')
    return products

def partition_by_phen(smiles_set: set) -> tuple[set, set]:
    phen:     set[str] = set()
    non_phen: set[str] = set()

    for smi in smiles_set:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and has_phen(mol):
            phen.add(smi)
        else:
            non_phen.add(smi)

    return phen, non_phen

def main(base_dir: str = '.'):
    n = get_current_iteration(base_dir)

    total_path = os.path.join(base_dir, TOTAL_FILE)

    if n == 0:
        seed_canon = canonicalize(SEED_SMILES)
        if seed_canon is None:
            raise ValueError(f'Seed SMILES is invalid: {SEED_SMILES!r}')

        iter_file     = os.path.join(base_dir, ITER_FILE.format(n=0))
        iter_all_file = os.path.join(base_dir, ITER_ALL_FILE.format(n=0))

        write_smiles_file(iter_file,     {seed_canon},
                          header='Iteration 0 — seed molecule (1,10-phenanthroline)')
        write_smiles_file(iter_all_file, {seed_canon},
                          header='Iteration 0 — all molecules')
        write_smiles_file(total_path,    {seed_canon},
                          header='total.smi — cumulative phen-containing molecules')

        print(f'[ITER 0] Seed written to {iter_file}, {iter_all_file}, {total_path}.')
        print(f'[ITER 0] Run again to generate iteration 1.')
        return

    prev_iter_file = os.path.join(base_dir, ITER_FILE.format(n=n - 1))
    curr_iter_file = os.path.join(base_dir, ITER_FILE.format(n=n))
    curr_all_file  = os.path.join(base_dir, ITER_ALL_FILE.format(n=n))

    print(f'\n{"="*60}')
    print(f'  Molecule Expander — Iteration {n}')
    print(f'{"="*60}')

    print(f'\n[Step 1] Reading input from {prev_iter_file} ...')
    if not os.path.isfile(prev_iter_file):
        raise FileNotFoundError(
            f'Previous iteration file not found: {prev_iter_file}\n'
            f'Run iteration {n-1} first.'
        )
    prev_smiles = read_smiles_file(prev_iter_file)
    prev_mols   = [Chem.MolFromSmiles(smi) for smi in prev_smiles]
    prev_mols   = [m for m in prev_mols if m is not None]
    print(f'  {len(prev_mols)} valid molecules loaded as reaction input.')

    print(f'\n[Step 2] Applying {len(forward_rxn)} reactions ...')
    all_products = run_reactions_and_dedup(prev_mols)
    print(f'  {len(all_products)} unique products after intra-iteration dedup.')

    print(f'\n[Step 3] Filtering for phenanthroline subgraph ...')
    phen_raw, non_phen = partition_by_phen(all_products)
    print(f'  Phen-containing : {len(phen_raw):>8,}')
    print(f'  Non-phen        : {len(non_phen):>8,}')

    print(f'\n[Step 4] Deduplicating phen molecules against {total_path} ...')
    total_smiles = read_smiles_file(total_path) if os.path.isfile(total_path) else set()
    print(f'  total.smi currently holds {len(total_smiles):,} phen molecules.')

    phen_new = phen_raw - total_smiles

    n_already_seen = len(phen_raw) - len(phen_new)
    print(f'  Phen molecules already in total.smi : {n_already_seen:>8,}  (removed)')
    print(f'  Genuinely new phen molecules        : {len(phen_new):>8,}')

    print(f'\n[Step 5] Writing {curr_iter_file} ...')
    write_smiles_file(
        curr_iter_file, phen_new,
        header=(f'Iteration {n} — {len(phen_new)} new phen-containing molecules '
                f'(deduplicated vs total.smi)')
    )
    print(f'  Written: {len(phen_new):,} molecules -> {curr_iter_file}')

    print(f'  Appending to {total_path} ...')
    append_smiles_file(
        total_path, phen_new,
        header=f'Iteration {n} — {len(phen_new)} new phen-containing molecules'
    )
    print(f'  total.smi now holds {len(total_smiles) + len(phen_new):,} '
          f'phen molecules.')

    print(f'\n[Step 6] Writing {curr_all_file} ...')
    all_new = phen_new | non_phen
    write_smiles_file(
        curr_all_file, all_new,
        header=(f'Iteration {n} — {len(all_new)} molecules total '
                f'({len(phen_new)} phen + {len(non_phen)} non-phen)')
    )
    print(f'  Written: {len(all_new):,} molecules -> {curr_all_file}')

    print(f'\n{"="*60}')
    print(f'  Iteration {n} complete')
    print(f'{"="*60}')
    print(f'  Input molecules (from iter_{n-1}.smi) : {len(prev_mols):>8,}')
    print(f'  Raw products (after intra-iter dedup) : {len(all_products):>8,}')
    print(f'  Phen-containing (before cross dedup)  : {len(phen_raw):>8,}')
    print(f'  Already in total.smi                  : {n_already_seen:>8,}')
    print(f'  New phen molecules -> iter_{n}.smi    : {len(phen_new):>8,}')
    print(f'  Non-phen molecules                    : {len(non_phen):>8,}')
    print(f'  All new molecules  -> iter_{n}_all    : {len(all_new):>8,}')
    print(f'  total.smi cumulative total            : '
          f'{len(total_smiles) + len(phen_new):>8,}')
    print(f'\n  Run again for iteration {n + 1}.')

def parse_args():
    parser = argparse.ArgumentParser(
        description='Polycyclic aromatic molecule expander for the n-CGL host pipeline.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--base_dir', type=str, default='.',
        help='Root directory containing iter sub-folders and total.smi.',
    )
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    main(base_dir=args.base_dir)
