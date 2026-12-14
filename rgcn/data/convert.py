import numpy as np
from rdkit import Chem

import torch
from torch_geometric.data import Data

from data.encode import atom_feature, bond_feature, divide_encoder

def row2data(row, target: list[str], train: bool, feat_len: int,
             encoder: dict) -> Data:

    encoder_atom_sym, encoder_atom_deg, encoder_atom_numH, \
        encoder_atom_val, encoder_atom_hyb, encoder_bond_type_stereo, \
        encoder_bond_type, encoder_bond_stereo = divide_encoder(encoder)

    smiles = row.smiles
    if train:
        y = []
        for tar in target:
            y.append(row[tar])

    m = Chem.MolFromSmiles(smiles)

    num_nodes = len(list(m.GetAtoms()))
    x = np.zeros((num_nodes, feat_len))
    xtmp = []
    for atom in m.GetAtoms():
        xtmp.append(atom_feature(atom, encoder_atom_sym, encoder_atom_deg,
                                 encoder_atom_numH, encoder_atom_val,
                                 encoder_atom_hyb))
    x[0:len(xtmp), 0:feat_len] = xtmp

    x = torch.from_numpy(x).float()

    i = 0
    num_edges = 2 * len(list(m.GetBonds()))
    edge_index = np.zeros((2, num_edges), dtype=np.int64)
    edge_feat = []

    for edge in m.GetBonds():
        u = min(edge.GetBeginAtomIdx(), edge.GetEndAtomIdx())
        v = max(edge.GetBeginAtomIdx(), edge.GetEndAtomIdx())

        edge_index[0, i] = u
        edge_index[1, i] = v
        edge_index[0, i + 1] = v
        edge_index[1, i + 1] = u
        edge_feat.append(bond_feature(edge, encoder_bond_type_stereo))
        edge_feat.append(bond_feature(edge, encoder_bond_type_stereo))
        i += 2

    edge_index = torch.from_numpy(edge_index)
    edge_feat = torch.from_numpy(np.array(edge_feat)).long()

    if train:
        y = torch.tensor(y).float()
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_feat=edge_feat,
            y=y,
            smiles=smiles
        )

    else:
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_feat=edge_feat,
            smiles=smiles
        )

    return data
