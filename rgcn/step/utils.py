from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect
from rdkit.Chem.rdmolops import (LayeredFingerprint,
                                 PatternFingerprint, RDKFingerprint)
from rdkit.Chem import DataStructs as DS

"""
Every reaction and substructure used in this code follows...
https://www.daylight.com/dayhtml/doc/theory/theory.smarts.html
"""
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
                               '[c:13][c:14]12')
]

backward_rxn = [
    AllChem.ReactionFromSmarts('[c&r6,C&r5:1](-[c]1[ch][ch]'
                               '[ch][ch][ch]1)>>[*:1]'),
    AllChem.ReactionFromSmarts('[r6:0][c:1]2[ch][ch][ch][ch][c:2]2'
                               '[r6:3]>>[*:0][c:1][c:2][*:3]'),
    AllChem.ReactionFromSmarts('[nr6:0]>>[ch&r6:0]'),
    AllChem.ReactionFromSmarts('c1c[c:2]2[c:3][c:4][c:5][c:6]3[c:7]'
                               '[c:8][c:9]4[c:10][c:11][c:12][c:13]1'
                               '[c:14]4[c:1]32>>[c:4]1[c:3][ch:2]'
                               '[c:1]2[c:6]([c:5]1)[c:7][c:8][c:9]1'
                               '[c:10][c:11][c:12][ch:13][c:14]12'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][c:2][c:1]2[c:6]([c:5]1)'
                               '[#7:7][c:9]1[c:10][c:11][c:12][c:13]'
                               '[c:14]12>>[c:4]1[c:3][ch:2][c:1]2[c:6]'
                               '([c:5]1)[ch][c&!h:7][c:9]1[c:10][c:11]'
                               '[c:12][ch:13][c:14]12'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][c:2][c:1]2[c:6]([c:5]1)'
                               '[#8:7][c:9]1[c:10][c:11][c:12][c:13]'
                               '[c:14]12>>[c:4]1[c:3][ch:2][c:1]2[c:6]'
                               '([c:5]1)[ch:7][ch][c:9]1[c:10][c:11]'
                               '[c:12][ch:13][c:14]12'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][c:2][c:1]2[c:6]([c:5]1)'
                               '[#16:7][c:9]1[c:10][c:11][c:12][c:13]'
                               '[c:14]12>>[c:4]1[c:3][ch:2][c:1]2[c:6]'
                               '([c:5]1)[ch:7][ch][c:9]1[c:10][c:11]'
                               '[c:12][ch:13][c:14]12')
]

rxn = forward_rxn + backward_rxn

sub = [Chem.MolFromSmarts('[c&R1&r6&H:4]1[c&R1&r6:3][n&R1&r6&!H:2]'
                          '[c&R2&r6:1]2[c&R2&r6:6]([c&R1&r6:5]1)[c&R1&r6:7]'
                          '[c&R1&r6:8][c&R2&r6:9]1[c&R1&r6:10][c&R1&r6&H:11]'
                          '[c&R1&r6:12][n&R1&r6&!H:13][c&R2&r6:14]12')]

gen_sub = [Chem.MolFromSmarts('[*]1:[*]:[*]:[*](-[#6]2:[#6]:[#6]:[#6]3:'
                              '[#6]:[#6]:[#6]4:[#6]:[#6]:[#6]:[#7]:[#6]:'
                              '4:[#6]:3:[#7]:2):[#7]:[*]:1')]

exc = [
    Chem.MolFromSmarts('[#7][#7]'),
    Chem.MolFromSmarts('[#7]=[#7]'),
    Chem.MolFromSmarts('[c&r6&R1&!H:1][c&r6&R1&!H:2][c&r6&R1&!H:3]'
                       '[c&r6&R1&!H:4]')
]

fingerprint = {
    'layered': LayeredFingerprint,
    'pattern': PatternFingerprint,
    'topology': RDKFingerprint,
    'morgan': GetMorganFingerprintAsBitVect
}

similarity = {
    'tanimoto': DS.TanimotoSimilarity,
    'dice': DS.DiceSimilarity,
    'cosine': DS.CosineSimilarity,
    'sokal': DS.SokalSimilarity,
    'russel': DS.RusselSimilarity,
    'kul': DS.KulczynskiSimilarity,
    'mc': DS.McConnaugheySimilarity
}
