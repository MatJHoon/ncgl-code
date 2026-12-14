import pickle
import math
import numpy as np

import pandas as pd
from collections import defaultdict
from rdkit import Chem

def combine_encoder(encoder_atom_sym: dict, encoder_atom_deg: dict,
                    encoder_atom_numH: dict, encoder_atom_val: dict,
                    encoder_atom_hyb: dict, encoder_bond_type_stereo: dict,
                    encoder_bond_type: dict,
                    encoder_bond_stereo: dict) -> dict:
    dict_ = {'atom_sym': encoder_atom_sym, 'atom_deg': encoder_atom_deg,
             'atom_numH': encoder_atom_numH, 'atom_val': encoder_atom_val,
             'atom_hyb': encoder_atom_hyb,
             'bond_type_stereo': encoder_bond_type_stereo,
             'bond_type': encoder_bond_type,
             'bond_stereo': encoder_bond_stereo}

    return dict_

def divide_encoder(dict_: dict) -> tuple[dict]:
    list_encoder = []
    encoder_name = ['atom_sym', 'atom_deg', 'atom_numH', 'atom_val',
                    'atom_hyb', 'bond_type_stereo',
                    'bond_type', 'bond_stereo']
    for name in encoder_name:
        list_encoder.append(dict_[name])

    return tuple(list_encoder)

def get_feature_len(encoder: dict) -> int:
    feat_len = 2
    for (key, value) in encoder.items():
        if 'atom' in key:
            feat_len += len(value)

    return feat_len

def create_encoders(logfile, df: pd.DataFrame) -> tuple[defaultdict]:
    encoder_atom_sym = defaultdict(lambda: len(encoder_atom_sym))
    encoder_atom_deg = defaultdict(lambda: len(encoder_atom_deg))
    encoder_atom_numH = defaultdict(lambda: len(encoder_atom_numH))
    encoder_atom_val = defaultdict(lambda: len(encoder_atom_val))
    encoder_atom_hyb = defaultdict(lambda: len(encoder_atom_hyb))
    encoder_bond_type = defaultdict(lambda: len(encoder_bond_type))
    encoder_bond_stereo = defaultdict(lambda: len(encoder_bond_stereo))
    encoder_bond_type_stereo = \
        defaultdict(lambda: len(encoder_bond_type_stereo))

    target = df['smiles'].values

    total_num = len(target)
    div = min(20, total_num)
    for i, smiles in enumerate(target):
        if i % int(total_num/div) == 0:
            logfile.write(f'Creating the label encoders for atoms, bond_type,'
                          f' and bond_stereo ...'
                          f' {math.ceil(i/total_num*100)}% done !\n')
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            logfile.write(f'Warning!!! {i}-th molecules with smiles: '
                          f'{smiles} can not converted to rdkit.Mol\n')
        for atom in m.GetAtoms():
            encoder_atom_sym[atom.GetSymbol()]
            encoder_atom_deg[atom.GetDegree()]
            encoder_atom_numH[atom.GetTotalNumHs()]
            encoder_atom_val[atom.GetTotalValence()]
            encoder_atom_hyb[atom.GetHybridization()]

        for bond in m.GetBonds():
            encoder_bond_type[bond.GetBondTypeAsDouble()]
            encoder_bond_stereo[bond.GetStereo()]
            atom1 = bond.GetBeginAtom().GetSymbol()
            atom2 = bond.GetEndAtom().GetSymbol()
            if atom1 > atom2:
                t = atom1
                atom1 = atom2
                atom2 = t
            bondstring = atom1+atom2

            encoder_bond_type_stereo[(bond.GetBondTypeAsDouble(),
                                      bond.GetStereo(), bondstring)]

    encoder_atom_sym = dict(encoder_atom_sym)
    encoder_atom_deg = dict(encoder_atom_deg)
    encoder_atom_numH = dict(encoder_atom_numH)
    encoder_atom_val = dict(encoder_atom_val)
    encoder_atom_hyb = dict(encoder_atom_hyb)
    encoder_bond_type = dict(encoder_bond_type)
    encoder_bond_stereo = dict(encoder_bond_stereo)
    encoder_bond_type_stereo = dict(encoder_bond_type_stereo)

    encoder = combine_encoder(encoder_atom_sym, encoder_atom_deg,
                              encoder_atom_numH, encoder_atom_val,
                              encoder_atom_hyb, encoder_bond_type_stereo,
                              encoder_bond_type, encoder_bond_stereo)
    return encoder

def atom_feature(atom, encoder_atom_sym: defaultdict,
                 encoder_atom_deg: defaultdict, encoder_atom_numH: defaultdict,
                 encoder_atom_val: defaultdict, encoder_atom_hyb: defaultdict):

    return np.array(one_of_k_encoding(atom.GetSymbol(), encoder_atom_sym)
                    + one_of_k_encoding(atom.GetDegree(), encoder_atom_deg)
                    + one_of_k_encoding(atom.GetTotalNumHs(),
                                        encoder_atom_numH)
                    + one_of_k_encoding(atom.GetTotalValence(),
                                        encoder_atom_val)
                    + one_of_k_encoding(atom.GetHybridization(),
                                        encoder_atom_hyb)
                    + [atom.IsInRing()]
                    + [atom.GetIsAromatic()])

def one_of_k_encoding(x, allowable_set: list) -> list:
    idx = allowable_set[x]
    one_hot = []
    for i in range(len(allowable_set)):
        if i != idx:
            one_hot.append(False)
        else:
            one_hot.append(True)
    return one_hot

def bond_feature(bond, encoder_bond_type_stereo: defaultdict) -> int:
    degree = bond.GetBondTypeAsDouble()
    stereo = bond.GetStereo()
    atom1 = bond.GetBeginAtom().GetSymbol()
    atom2 = bond.GetEndAtom().GetSymbol()
    if atom1 > atom2:
        t = atom1
        atom1 = atom2
        atom2 = t
    bondstring = atom1 + atom2
    return encoder_bond_type_stereo[(degree, stereo, bondstring)]

def update_encoder(logfile, df_full, active_cycle):

    dir_data = f'./active_learning/cycle_{active_cycle}/data'
    next_data = f'./active_learning/cycle_{active_cycle+1}/data'

    encoder = create_encoders(logfile, df_full)

    with open(f'{dir_data}/encoder.pkl', 'rb') as f:
        orig_encoder = pickle.load(f)

    flag = True

    for name, orig_dict in orig_encoder.items():
        orig_keys = orig_dict.keys()
        dict_ = encoder[name]
        for key in dict_.keys():
            if key not in orig_keys:
                flag = False
                logfile.write(f'{key} is not in original encoder: {name}\n')
                logfile.write('Appending keys to the encoder\n')
                orig_dict[key] = len(orig_keys)

    if flag:
        logfile.write('No updates in encoders.\n')
        logfile.write('Using the same encoders for next'
                      ' active learning cycle.\n')

    with open(f'{next_data}/encoder.pkl', 'wb') as f:
        pickle.dump(dict(orig_encoder), f)
    
    return flag, orig_encoder
