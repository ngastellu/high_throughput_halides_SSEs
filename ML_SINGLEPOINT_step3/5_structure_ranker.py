# This script post-process the X MACE-OMAT relaxed structures using their MLIP single point energy and save only the lowest energy structure to Structures_ranked_ML
##########################################################################
"""Stage 3 - keep, for each material, the structure with the lowest single-point energy (Structures_ranked_ML)."""

ML_level = 'MACE-OMAT'
stt_from_ML = 'MACE-OMAT'
##########################################################################
from monty.serialization import dumpfn, loadfn
from universal_structure_opener import partial_structure_opener,structure_saver
import os
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
main_directory = os.path.join('Test')
saving_directory = os.path.join(main_directory,'Structures_ranked_ML')
os.makedirs(saving_directory, exist_ok=True)
relaxation_directory = os.path.join(main_directory,f'ML_RELAXATION_step2/{stt_from_ML}')
energy_directory = os.path.join(main_directory,'ML_SINGLEPOINT_step3')
##########################################################################
data_resume = loadfn(fn=os.path.join(main_directory,"Materials-summary_step3.json"))
datas = loadfn(os.path.join(energy_directory,f'Materials-energy_{ML_level}.json'))['mat_id']
for i in range(10100):
    mat_idx = i
    nb_stts = data_resume['mat_id'][str(i)]['stts']
    energies = datas[str(i)]['energy']
    if len(energies) != nb_stts:
        raise ValueError(f'Not the same number of SP than stts in {str(i)}')
    index = energies.index(min(energies))
    one_stt_list = partial_structure_opener(filename=os.path.join(relaxation_directory,f'{stt_from_ML}_{mat_idx}-structures-relaxed.txt.gz'),oxidation_dict=oxidation_dict,
                                   start=index,end=index+1)
    structure_saver(os.path.join(saving_directory,f'{stt_from_ML}_{mat_idx}-structure-relaxed.txt'),one_stt_list,compressed=True)
    # Keep track of index
    data_resume['mat_id'][str(i)]['min_stt_id'] = index
    data_resume['mat_id'][str(i)]['min_energy'] = energies[index]

dumpfn(data_resume,os.path.join(main_directory,"Materials-summary_step3.json"))




