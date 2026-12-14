import sys

from ase.io import read, write
from rdkit import Chem

SMARTS = ('[c&R1&r6&H:4]1[c&R1&r6:3][n&R1&r6&!H:2][c&R2&r6:1]2[c&R2&r6:6]'
          '([c&R1&r6:5]1)[c&R1&r6:7][c&R1&r6:8][c&R2&r6:9]1[c&R1&r6:10]'
          '[c&R1&r6&H:11][c&R1&r6:12][n&R1&r6&!H:13][c&R2&r6:14]12')

def detect_phen(mol):
    patt = Chem.MolFromSmarts(SMARTS)
    return mol.GetSubstructMatches(patt) if mol.HasSubstructMatch(patt) else ()

def li_pos_for(positions, phen_index, t=0.56):
    carbon_pos = [positions[i] for i in (phen_index[5], phen_index[-5])]
    nitrogen_pos = [positions[i] for i in (phen_index[2], phen_index[-2])]
    return (nitrogen_pos[0] * (1 + t) - carbon_pos[0] * t
            + nitrogen_pos[1] * (1 + t) - carbon_pos[1] * t) / 2

def main():
    smi = open('smiles').readline()
    idx = detect_phen(Chem.MolFromSmiles(smi))
    if not idx:
        sys.exit('add_li_single: no phenanthroline site found')

    import os
    d = os.getcwd()
    for _ in range(4):
        f = os.path.join(d, 'li_site')
        if os.path.exists(f):
            break
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    else:
        f = None
    if not f or not os.path.exists(f):
        sys.exit('add_li_single: li_site file not found in cwd or its parent')
    site = int(open(f).read().strip())
    if site >= len(idx):
        sys.exit(f'add_li_single: site {site} requested, only {len(idx)} sites found')

    data = read('system_opt.xyz')
    data.append('Li')
    data.positions[-1] = li_pos_for(data.get_positions(), idx[site])
    write('li.xyz', data, format='xyz')
    print(f'add_li_single: one Li on site {site}/{len(idx)}')

if __name__ == '__main__':
    main()
