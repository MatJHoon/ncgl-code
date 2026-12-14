import os
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'ncgl-data')
P = dict(
    kmc=f'{DATA}/7_film_transport/kmc/kmc_mu.csv',
    gc=f'{DATA}/7_film_transport/network/gc_table.csv',
    film=f'{DATA}/7_film_transport/tables/film_metrics.csv',
    mol=f'{DATA}/7_film_transport/tables/molecules_40.csv',
    forty=f'{DATA}/4_candidates/stage2_400_to_40/stage2_40.csv',
    ten=f'{DATA}/4_candidates/stage3_40_to_10/stage3_40_to_10.csv',
)
REF = ('BPhen', 'BCP', 'NBPhen')


def load():
    mol = pd.read_csv(P['mol'])
    lam = pd.read_csv(P['forty'])[['smiles', 'reorg']]
    mol = mol.merge(lam, on='smiles', how='left', validate='1:1')
    film = pd.read_csv(P['film'])[['ea_label', 'sigma_e_meV', 'J2r2_mean_1e-3eV2A2']]
    mol = mol.merge(film.rename(columns={'sigma_e_meV': 'sigma_e', 'J2r2_mean_1e-3eV2A2': 'J2r2'}),
                    on='ea_label', validate='1:1')
    mol = mol.merge(pd.read_csv(P['gc']), on='ea_label', validate='1:1')

    k = pd.read_csv(P['kmc'])
    kc = k[k.cell.isin(mol.ea_label)]
    upper = kc.set_index('cell').upper_bound.rename('upper')
    k3 = kc.set_index('cell').mu_zz
    mol['log10_mu_kmc'] = np.log10(mol.ea_label.map(k3).abs())
    mol['upper'] = mol.ea_label.map(upper).fillna(False).astype(bool)
    mol['selected'] = mol.ea_label.isin(set(pd.read_csv(P['ten']).ea_label))
    assert len(mol) == 40 and mol.notna().all().all() and mol.selected.sum() == 10

    r = k[k.cell.isin(REF)]
    ref = pd.DataFrame({'name': r.cell.values, 'log10_mu_kmc': np.log10(r.mu_zz.abs()).values})
    assert len(ref) == 3
    return mol.reset_index(drop=True), ref
