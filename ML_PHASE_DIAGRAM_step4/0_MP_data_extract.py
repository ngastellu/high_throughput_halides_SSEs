# Pablo: July 11, 2025
# This script extract the MP materials that are needed for PhaseDiagrams from a local copy of MaterialsProject.

ML_level = 'MACE-OMAT'
##########################################################################################
from monty.serialization import dumpfn, loadfn
import time
import os
##########################################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yx0194/Python/PhaseII_10100mats')
current_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
MP_directory = os.path.join(main_directory,'DATAS_MP')
##########################################################################################
halides, metals = ['F','Cl','Br','I','O'], ['Ca','Y','Ti','Zr','Ta','Zn','Al','In','Si','Bi']
all_elemets = halides+metals
##########################################################################################
## 1) Find all elements from MP that will be needed in the PhaseDiagrams
##########################################################################################
# Load the dict containing all MP materials: composition only (light file)
data_mp_id = loadfn(os.path.join(MP_directory,'all_materials_from_MP_only_compositions.json'))


mp_ids = []
for i in data_mp_id['mp-id']:
     elem = data_mp_id['mp-id'][i]['elements']
     # Safeguard to verify that we check all elements
     nb_elem_left = len(elem)
     # Keep count of number of metal and halide. Shouldn't be higher than Li_x M_a M'_b M"_c X_y X'_z
     count_met, count_hal = 0,0
     # Loop over all elements. Break if more than 3 metals or more than 2 halides.
     for el in elem:
         if el in metals:
             nb_elem_left -= 1
             count_met +=1
         if count_met > 3:
             break
         if el == 'Li':
             nb_elem_left -= 1
         if el in halides:
             nb_elem_left -= 1
             count_hal +=1
         if count_hal > 2:
             break
     # Check if each element was found in the structure, check if there is no more than 3 metals and no more than 2 halides
     if nb_elem_left == 0 and count_met < 4 and count_hal <3:
          mp_ids.append(i)

print(f"Found {len(mp_ids)} mp-ids!",flush=True)
##########################################################################
unknown_mp_ids = mp_ids
already_data = {'mp-id':{}}
##########################################################################
## Note: Optional, may be useful if need to extend the PhaseDiagram DB. (example: interrogating MP gives more elements than previously)
# Check if already calculated data
check_need_extension = False
if check_need_extension:
    already_data = loadfn(os.path.join(MP_directory,'phase2-all_materials_from_MP-for_PD_v2.json'))
    unknown_mp_ids = []
    known_mp_ids = list(already_data['mp-id'].keys())
    for mp_id in mp_ids:
         if not (mp_id in known_mp_ids):
              unknown_mp_ids.append(mp_id)

    print(f"We already calculated {len(known_mp_ids)} mp-id and need to calculate the remaining new {len(unknown_mp_ids)}!", flush=True)
##########################################################################
## 2) Load all datas from MP, extract structures
##########################################################################
# Load all datas from MP, extract structures    
data_MP = loadfn(os.path.join(MP_directory,'all_materials_from_MP.json'))

# Loop over the mp_id that need to be calculated
for mp_id in unknown_mp_ids:
    stt = data_MP['mp-id'][mp_id]['structure']
    # update the dictionary and save informations
    already_data['mp-id'][mp_id] = {'composition':data_mp_id['mp-id'][mp_id]['composition'], 'structure':stt,'space_group':stt.get_space_group_info(),'volume':stt.volume}
# Add "elements" entry 
for mp_id in mp_ids:
     already_data['mp-id'][mp_id]['elements'] = data_mp_id['mp-id'][mp_id]['elements']

# Save the dictionary
dumpfn(already_data,os.path.join(current_directory,'phase2-all_materials_from_MP-for_PD.json')) 

print('Finished')
