# This script constructs the MP entries needed for the PhaseDiagrams.

"""Stage 4 - build the computed entries of the Materials Project phases with the MLIP energies."""

ML_level = 'MACE-OMAT'
from monty.serialization import dumpfn, loadfn
# from https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/phase-diagrams-pds
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
import os

main_directory = os.path.join('Test')
parent_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
current_directory = os.path.join(parent_directory,'FULL_ML')
os.makedirs(current_directory, exist_ok=True)
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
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
#     if sum([l in composition for l in lo]) == len(lo):

def append_parameters(my_entry):
    els = [i.name for i in my_entry.structure.elements]
    my_entry.parameters['run_type'] = 'GGA'
    my_entry.parameters['potcar_symbols'] = [potcar_symbols[el] for el in els]
    return my_entry

# Load the 10100 mats dictionary
MP_datas = loadfn(os.path.join(parent_directory,'Materials-all_materials_from_MP-for_PD.json'))

# Loop over the MP mats
mp_entries = []
for mp_id in MP_datas['mp-id']:
    stt = MP_datas['mp-id'][mp_id]['structure']
    energy = MP_datas['mp-id'][mp_id][f'{ML_level}_energy']
    # Make a fake ComputedStructureEntry with MLIP energy
    my_entry = ComputedStructureEntry(stt,energy)
    # Fake that it was a DFT-PBE calculation
    my_entry = append_parameters(my_entry)
    # Apply MPCorrection if needed
    Processed_entry = MaterialsProject2020Compatibility('GGA',
            check_potcar_hash=False
            ).process_entry(my_entry)
    mp_entries.append(Processed_entry)

# Save the entries
dumpfn(mp_entries,os.path.join(current_directory,f'entries-{len(MP_datas["mp-id"])}_mp-for_PD-ML_energies.json'))




