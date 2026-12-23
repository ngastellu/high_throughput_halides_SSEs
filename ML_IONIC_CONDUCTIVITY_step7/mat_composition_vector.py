"""MatCompositionVector: composition (Li, metals, anions) of a material as a numerical vector.

Run as a script, it writes DIMENSIONALITY_REDUCTION/compositions_vector.npy (row k = mat_id k)."""

from pathlib import Path
from collections import Counter
import numpy as np
from universal_structure_opener import structure_opener
from md_run_status_check import oxidation_dict

MAIN_DIR = Path('Test')
STTS_DIR = MAIN_DIR / 'Structures_ranked_ML'

class MatCompositionVector:
    def __init__(self, mat_id):
        self.mat_id = mat_id
        stt = structure_opener(filename=str(STTS_DIR / f'MACE-OMAT_{mat_id}-structure-relaxed.txt.gz'), oxidation_dict=oxidation_dict)[0]
        symbols = [s.symbol for s in stt.species]
        self.counter = Counter(symbols)

    def to_array(self):
        nLi = self.counter['Li']

        # anions
        nF = self.counter['F']
        nCl = self.counter['Cl']
        nBr = self.counter['Br']
        nI = self.counter['I']
        nO = self.counter['O']

        # cations
        nAl = self.counter['Al']
        nBi = self.counter['Bi']
        nCa = self.counter['Ca']
        nIn = self.counter['In']
        nSi = self.counter['Si']
        nTa = self.counter['Ta']
        nTi = self.counter['Ti']
        nY = self.counter['Y']
        nZn = self.counter['Zn']
        nZr = self.counter['Zr']

        comp_vector = np.array([nLi,
                                nF, nCl, nBr, nI, nO,
                                nAl, nBi, nCa, nIn, nSi, nTa, nTi, nY, nZn, nZr])
        assert comp_vector.sum() == sum(self.counter.values()), f'Error vectorizing mat ID {self.mat_id}!\nSum of vector elements = {comp_vector.sum()}\nSum of counter values = {sum(self.counter.values())}'
        return comp_vector

if __name__ == "__main__":
    from tqdm import tqdm

    all_comps = np.zeros((10100, 16))
    for k, mat_id in tqdm(enumerate(range(10100))):
        matcomp = MatCompositionVector(mat_id)
        all_comps[k] = matcomp.to_array()

    np.save(MAIN_DIR / 'DIMENSIONALITY_REDUCTION' / 'compositions_vector.npy', all_comps)





