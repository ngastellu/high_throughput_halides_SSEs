# Pablo: July 11, 2025
# This script constructs the entries of the 10100 materials by faking that the MLIP SP is a DFT-PBE calculation result.

relaxer_MLIP = 'CHGNet'
##########################################################################
from monty.serialization import dumpfn, loadfn
from universal_structure_opener import structure_opener
# from https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/phase-diagrams-pds
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
import os
##########################################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yx0194/Python/PhaseII_10100mats')
current_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
stts_directory = os.path.join(main_directory,'Structures_ranked_ML')
##########################################################################
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
##########################################################################
potcar_symbols = {
        'Li':'PAW_PBE Li_sv 10Sep2004',
        'In':'PAW_PBE In_d 06Sep2000',
        'Cl':'PAW_PBE Cl 06Sep2000',
        'F':'PAW_PBE F 08Apr2002',
        'Br':'PAW_PBE Br 06Sep2000',
        'I':'PAW_PBE I 08Apr2002',
        'O':'PAW_PBE O 08Apr2002',
        'Ca':'PAW_PBE Ca_sv 06Sep2000',
        'Y':'PAW_PBE Y_sv 25May2007',
        'Ti':'PAW_PBE Ti_pv 07Sep2000',
        'Zr':'PAW_PBE Zr_sv 04Jan2005',
        'Ta':'PAW_PBE Ta_pv 07Sep2000',
        'Zn':'PAW_PBE Zn 06Sep2000',
        'Al':'PAW_PBE Al 04Jan2001',
        'Si':'PAW_PBE Si 05Jan2001',
        'Bi':'PAW_PBE Bi 08Apr2002',
        }
# Little script to identify a material then use MPStaticSet to determine the POTCAR name
# for mat_id in data_resume['mat_id']:
#     composition = data_resume['mat_id'][mat_id]['composition']
#     lo =  ['I','O','Ca','Y','Zr']
#     if sum([l in composition for l in lo]) == len(lo):
#         print(mat_id)
##########################################################################
def append_parameters(my_entry):
    els = [i.name for i in my_entry.structure.elements]
    my_entry.parameters['run_type'] = 'GGA'
    my_entry.parameters['potcar_symbols'] = [potcar_symbols[el] for el in els] 
    return my_entry
##########################################################################
# Load the 10100 mats dictionary
datas = loadfn(os.path.join(main_directory,'phase2-resume_v3.json'))

# Loop over the 10100 mats
datas_entries = []
for mat_id in datas['mat_id']:
    # Important to set oxidation=None. If we provide a decorated structure, ComputedStructureEntry will consider that its elements are Species instead of Element
    stt = structure_opener(os.path.join(stts_directory,f'{relaxer_MLIP}_{mat_id}-structure-relaxed.txt.gz'),oxidation_dict=None)[0]
    energy = datas['mat_id'][mat_id]['min_energy']
    # Make a fake ComputedStructureEntry with MLIP energy
    my_entry = ComputedStructureEntry(stt,energy)
    # Fake that it was a DFT-PBE calculation
    my_entry = append_parameters(my_entry)
    my_entry.data['oxidation_states'] = oxidation_dict
    # Apply MPCorrection
    Processed_entry = MaterialsProject2020Compatibility('GGA',
            check_potcar_hash=False
            ).process_entry(my_entry)
    datas_entries.append(Processed_entry)
# Save the entries
dumpfn(datas_entries,os.path.join(current_directory,'entries-10100mats-ML_energies.json'))

