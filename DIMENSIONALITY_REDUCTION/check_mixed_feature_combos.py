from math import comb
import numpy as np
from tqdm import tqdm
from mpi4py import MPI
from utils_feature_selection import count_mixed_feature_combinations, mixed_combination_from_index


def list_feature_combos(n, nb_features_stt, nb_features_comp, rank=0, nprocs=1):
    n_combos = count_mixed_feature_combinations(n, nb_features_stt, nb_features_comp) 
    

    start = rank * n_combos // nprocs
    stop = (rank + 1) * n_combos // nprocs
    print(f'Rank {rank}: {start = } ---> {stop = }')

    n_combos = stop - start # local to rank
    feature_subsets = np.zeros((n_combos, n), dtype='int')

    best_score = -np.inf
    if rank == nprocs - 1:
        iterator = tqdm(enumerate(range(start, stop)), total=n_combos)
    else:
        iterator = enumerate(range(start, stop))
    for j, k in iterator:
        feature_subsets[j,:] = mixed_combination_from_index(nb_features_stt, nb_features_comp, n, k)

    return feature_subsets



comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()

nb_features_stt = 20
nb_features_comp = 15

nfeatures = 2

fcs = list_feature_combos(nfeatures, nb_features_stt, nb_features_comp, rank, nprocs)


np.save(f'feature_combos-{rank}.npy', fcs)
        