# This script orders the 10100 materials by increasing number of structures (used to distribute the jobs of steps 2 and 3).
"""Stage 1 - order the materials by increasing number of structures (Materials_ordered_by_nb_stts.npy); this order distributes the jobs of stages 2 and 3."""

from monty.serialization import loadfn
import os
import numpy as np
main_directory = os.path.join('Test')
data = loadfn(os.path.join(main_directory,'Materials-summary.json'))['mat_id']
# Make a tuple of (nb_stts, mat_id)
mat_by_nb = [(data[i]['stts'],i) for i in data]
# Order the materials only by nb_stts (to keep the pseudo mat_ids ordering in when they have the same number of stts)
ordered_mat_by_nb_stts = [mat_id for _, mat_id in sorted(mat_by_nb,key=lambda i: i[0])]

np.save(os.path.join(main_directory,'PREPARE_STRUCTURES_step1','Materials_ordered_by_nb_stts.npy'), ordered_mat_by_nb_stts)


