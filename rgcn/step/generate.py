from rdkit import Chem
from rdkit.Chem.rdchem import RingInfo, Mol
import numpy as np

from step.utils import rxn, sub, exc

def mutualex(x: list, y: list) -> int:
    flag = 0
    for i in range(len(x)):
        if x[i] in y:
            flag += 1
    return flag

def minimum_dist(coor_ring: list[list[float]],
                 coor_atom: list[float]) -> float:
    mindist = 10
    for coor in coor_ring:
        dist = np.linalg.norm(np.subtract(coor, coor_atom))
        if dist < mindist:
            mindist = dist
    return mindist

def get_xy(mol) -> list[list[float]]:
    XYZ = Chem.MolToMolBlock(mol)
    xyz = []
    coor = []
    string = ''
    for r in XYZ:
        if r != '\n':
            string += r
        else:
            xyz.append(string)
            string = ''
    idx = 4
    while len(xyz[idx].split()) > 4:
        coor.append([float(xyz[idx].split()[0]), float(xyz[idx].split()[1])])
        idx += 1
    return coor

def get_member(mol) -> list[list[int]]:
    ring = Mol.GetRingInfo(mol)
    member = RingInfo.AtomRings(ring)
    member = list(member)

    for i in range(len(member)):
        member[i] = list(member[i])
    for i in range(len(member)):
        for j in range(len(member)):
            if i != j and mutualex(member[i], member[j]) > 1:
                member[i] += member[j]
                member[i] = list(set(member[i]))
                member[j] = []
    if [] in member:
        member = list(filter(lambda a: a != [], member))
    return member

def check_planar(mol, member: list[list[int]]) -> bool:
    flag = 0
    coor = get_xy(mol)
    for i in range(len(member)):
        coor_ring = []
        for j in range(len(member[i])):
            coor_ring.append(coor[member[i][j]])
        for k in range(len(coor)):
            if k not in member[i]:
                if minimum_dist(coor_ring, coor[k]) < 1.4:
                    flag += 1
    return True if flag == 0 else False

def check_sub(mol, sub: list, contain: bool) -> bool:
    flag = 0

    for _, subgraph in enumerate(sub):
        if mol.HasSubstructMatch(subgraph):
            flag += 1

    if contain:
        return True if flag == len(sub) else False
    else:
        return True if flag == 0 else False

def check_mol(mol, config: dict) -> bool:
    flag = []

    if config['sub'] and len(sub) > 0:
        flag.append(check_sub(mol, sub, True))

    if config['exc'] and len(exc) > 0:
        flag.append(check_sub(mol, exc, False))

    member = get_member(mol)

    if config['max_ring'] > 0:
        for ring in member:
            if len(ring) > config['max_ring']*4 + 2:
                flag.append(False)
                break

    if config['max_chain'] > 0:
        if len(member) > config['max_chain']:
            flag.append(False)

    if config['planar']:
        flag.append(check_planar(mol, member))

    return False if False in flag else True

def generation(reactant: str, config: dict,
               redundant: list[str], origin: str) -> tuple[list[str],
                                                           list[str]]:
    prod_set = []
    for j, rxntype in enumerate(rxn):
        if Chem.MolFromSmiles(reactant) is not None:
            rxn_list = rxntype.RunReactants((Chem.MolFromSmiles(reactant),))
            for i, reax in enumerate(rxn_list):
                product_smiles = [Chem.MolToSmiles(x, 1) for x in reax][0]
                product = Chem.MolFromSmiles(product_smiles)

                if product is not None:
                    canonical_smiles = Chem.MolToSmiles(product, canonical=True)
                    if canonical_smiles not in redundant:
                        if check_mol(product, config):
                            prod_set.append(canonical_smiles)
    origin = [origin for _ in range(len(prod_set))]
    return prod_set, origin
