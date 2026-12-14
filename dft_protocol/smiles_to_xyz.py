from rdkit import Chem
from rdkit.Chem import AllChem

smiles_file = open('smiles', 'r')
smiles = str(smiles_file.readline().strip())

m = Chem.MolFromSmiles(str(smiles))
m = Chem.AddHs(m)
Chem.AllChem.EmbedMolecule(m)
AllChem.rdmolfiles.MolToXYZFile(m,'start.xyz')

f = open("result.txt", 'w')
f.write("Smiles,{}\n".format(str(smiles)))
f.close()

