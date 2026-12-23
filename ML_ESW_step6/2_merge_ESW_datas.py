# This script allows to merge the 245 dictionaries containing the raw ESW datas for each batches of 10 GPPDs.
"""Stage 6 - merge the 245 batch files of raw ESW data into Materials-summary_ESW_datas.json."""

from monty.serialization import dumpfn, loadfn
import os

main_directory = os.path.join('Test')
current_directory = os.path.join(main_directory,'ML_ESW_step6')
full_dict = {'mat_id':{}}
for PD_nb in range(245):
    PD_dict = loadfn(os.path.join(current_directory,'ESW_datas',f'Materials-summary_ESW_datas-{PD_nb}.json'))
    for i in PD_dict['mat_id']:
        try:
            datas = PD_dict['mat_id'][i]['ESW']['potentials_and_energies_above_hulls_per_atom_fullML']
            full_dict['mat_id'][i] = {'ESW': {'potentials_and_energies_above_hulls_per_atom_fullML':datas}}
        except (KeyError, TypeError):
            continue

dumpfn(full_dict,os.path.join(current_directory,'Materials-summary_ESW_datas.json'))




