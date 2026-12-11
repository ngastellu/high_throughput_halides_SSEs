# Pablo: July 15, 2025
# This script allows to merge the 245 dictionaries containing the raw ESW datas for each batches of 10 GPPDs.
##########################################################################
from monty.serialization import dumpfn, loadfn
import numpy as np
import os
##########################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yy1098')
current_directory = os.path.join(main_directory,'ML_ESW_step7')
##########################################################################
full_dict = {'mat_id':{}}
for PD_nb in range(245):
    PD_dict = loadfn(os.path.join(current_directory,'ESW_datas',f'phase2-resume_ESW_datas_v7-{PD_nb}.json'))
    for i in PD_dict['mat_id']:
        try:
            datas = PD_dict['mat_id'][i]['ESW']['potentials_and_energies_above_hulls_per_atom_fullML']
            full_dict['mat_id'][i] = {'ESW': {'potentials_and_energies_above_hulls_per_atom_fullML':datas}}
        except:
            continue

dumpfn(full_dict,os.path.join(current_directory,f'phase2-resume_ESW_datas_v7.json'))
