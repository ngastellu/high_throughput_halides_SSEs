# Pablo Roseiro: July 24, 2025
# Update of {'charge':[j,i],'fraction':[0.25,5.75]} -> {'charge':[i,j],'fraction':[5.75,0.25]}, to set a better order for fake anions.

# Pablo Roseiro: July 21, 2025
# This script prepares all bp_ids dictionaries for a given chemical space:
# 1) possible charges of metals and anions
# 2) possible fractions of metals and anions

# It was designed to start from a Li_3 M_1 X_6 ratio structure.

# It calculates the number of Li needed in the structure by taking the opposite of the total charge of anions + metals
# It saves each bp as a dict:
#       {'Li':int,
#        'metal':{'charge':list[int],
#                 'fraction':list[float]},
#        'anion':{'charge':list[int],
#                 'fraction':list[float]}}

# Note: The bp_ids were taken as the indexes of these lists.

##########################################################################

"""Stage 0 - enumerate the blueprints (bp_id) of the chemical space: allowed charges and fractions of the metals and anions for a Li3-M-X6 stoichiometry.

Output: Test/BLUEPRINTS_step0/combinations_blueprints.json (the bp_id is the index in this list)."""

from logging_utils import get_logger
logger = get_logger(__file__)

# Possible charges of metals
ch_x = [2,3,4,5]
# Possible charges of anions
ch_y = [-1,-2]

# List to store all the bp_id dicts
big_dict = []


##########################################################################
# 1) Prepare each type of bp_ids
##########################################################################
# LiXY6
all_charges = []
for i in ch_y:
    for j in ch_x:
        val = 6*i+j
        if val not in all_charges:
            big_dict.append({'Li':-val,'metal':{'charge':[j],'fraction':[1]},'anion':{'charge':[i],'fraction':[6]}})
            all_charges.append(val)
logger.info('LiXY6: %s', len(all_charges))
##########################################################################
# LiXY5.75Ya0.25
all_charges = []
for i in ch_y:
    for j in ch_y:
        for k in ch_x:
            val = 5.75*i + 0.25*j + k
            if val not in all_charges:
                big_dict.append({'Li':-val,'metal':{'charge':[k],'fraction':[1]},'anion':{'charge':[i,j],'fraction':[5.75,0.25]}})
                all_charges.append(val)
logger.info('LiXY5.75Ya0.25: %s', len(all_charges))
##########################################################################
# LiX0.5Xa0.5Y6
all_charges = []
for i in ch_y:
    for j in ch_x:
        for k in ch_x:
            val = 6*i + 0.5*j + 0.5*k
            if val not in all_charges:
                big_dict.append({'Li':-val,'metal':{'charge':[j,k],'fraction':[0.5,0.5]},'anion':{'charge':[i],'fraction':[6]}})
                all_charges.append(val)
logger.info('LiX0.5Xa0.5Y6: %s', len(all_charges))
##########################################################################
# LiX0.5Xa0.5Y5.75Ya0.25
all_charges = []
for i in ch_y:
    for j in ch_y:
        for k in ch_x:
            for l in ch_x:
                val = 5.75*i + 0.25*j + 0.5*k + 0.5*l
                if val not in all_charges:
                    big_dict.append({'Li':-val,'metal':{'charge':[k,l],'fraction':[0.5,0.5]},'anion':{'charge':[i,j],'fraction':[5.75,0.25]}})
                    all_charges.append(val)
logger.info('LiX0.5Xa0.5Y5.75Ya0.25: %s', len(all_charges))
##########################################################################
# LiX0.75Xa0.25Y6
count = 0
all_charges = []
for i in ch_y:
    for j in ch_x:
        for k in ch_x:
            val = 6*i + 0.75*j + 0.25*k
            count+=1
            if val not in all_charges:
                big_dict.append({'Li':-val,'metal':{'charge':[j,k],'fraction':[0.75,0.25]},'anion':{'charge':[i],'fraction':[6]}})
                all_charges.append(val)
logger.info('LiX0.75Xa0.25Y6: %s', len(all_charges))#,count)
##########################################################################
# LiX0.75Xa0.25Y5.75Ya0.25
count = 0
all_charges = []
for i in ch_y:
    for j in ch_y:
        for k in ch_x:
            for l in ch_x:
                val = 5.75*i + 0.25*j + 0.75*k + 0.25*l
                count+=1
                if val not in all_charges:
                    big_dict.append({'Li':-val,'metal':{'charge':[k,l],'fraction':[0.75,0.25]},'anion':{'charge':[i,j],'fraction':[5.75,0.25]}})
                    all_charges.append(val)
logger.info('LiX0.75Xa0.25Y5.75Ya0.25: %s', len(all_charges))#,count)
##########################################################################
# LiX0.5Xa0.25Xb0.25Y6
all_charges = []
for i in ch_y:
    for j in ch_x:
        for k in ch_x:
            for l in ch_x:
                val = 6*i + 0.5*j + 0.25*k + 0.25*l
                if val not in all_charges:
                    big_dict.append({'Li':-val,'metal':{'charge':[j,k,l],'fraction':[0.5,0.25,0.25]},'anion':{'charge':[i],'fraction':[6]}})
                    all_charges.append(val)
logger.info('LiX0.5Xa0.25Xb0.25Y6: %s', len(all_charges))
##########################################################################
# LiX0.5Xa0.25Xb0.25Y5.75Ya0.25
all_charges = []
for i in ch_y:
    for j in ch_y:
        for k in ch_x:
            for l in ch_x:
                for m in ch_x:
                    val = 5.75*i + 0.25*j + 0.5*k + 0.25*l + 0.25*m
                    if val not in all_charges:
                        big_dict.append({'Li':-val,'metal':{'charge':[k,l,m],'fraction':[0.5,0.25,0.25]},'anion':{'charge':[i,j],'fraction':[5.75,0.25]}})
                        all_charges.append(val)
logger.info('X0.5Xa0.25Xb0.25Y5.75Ya0.25: %s', len(all_charges))

##########################################################################
# 2) Save the list of dictionaries
##########################################################################
from monty.serialization import dumpfn
import os
os.makedirs(os.path.join('Test', 'BLUEPRINTS_step0'), exist_ok=True)
dumpfn(big_dict, fn=os.path.join('Test', 'BLUEPRINTS_step0', 'combinations_blueprints.json'), indent=1)




