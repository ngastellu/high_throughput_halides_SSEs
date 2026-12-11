#!/usr/bin/env python3


from pathlib import Path
import numpy as np
from scipy.spatial import KDTree
from pymatgen.core import Structure
from radii import RADII_DICT



def unit_cell_indices(frac_coords_supercell,frac_coords_unit_cell):
    """Identifies which atoms in supercell belong to the 'fundamental' unit cell (i.e. the one at
    the center of the 3x3x3 supercell).
    Returns the indices of the atoms in the fundamental cell.
    
    The arg `nb_in_unit_cell` is the number of atoms in the original unit cell. It is used to ensure
    that this function returns the correct number of indices.
    """

    
    rescaled_shifted = (frac_coords_unit_cell) * (1/3) + (1/3) #assuming 3x3x3 supercell
    iunit = {np.all(np.isclose(frac_coords_supercell, u), axis=1).nonzero()[0][0] for u in rescaled_shifted}
    #iunit = set((np.all(frac_coords_supercell => (1/3), axis=1) * np.all(frac_coords_supercell < (2/3), axis=1)).nonzero()[0])
    
    nb_in_unit_cell = frac_coords_unit_cell.shape[0]
    n_unit2 = len(iunit)
    assert nb_in_unit_cell == n_unit2, f"""[features.unit_cell_indices] ERROR: Mismatch between unit cells!
    # of atoms in reconstructed unit cell = {n_unit2}
    # of atoms in ACTUAL unit cell = {nb_in_unit_cell}"""

    return iunit

def partition_cell(cell, anion_symbol):
    """Splits a structure into three lists of site indices (implemented as sets): 
        - ili: indices of sites occupied by lithium
        - ianion: indices of sites occupied by anion (specified by `anion_symbol`)
        - inotli: indices of sites occupied by any other element than Li"""
    
    ili = set(cell.indices_from_symbol('Li'))
    iall = set(range(len(cell)))
    inotli = iall - ili
    if anion_symbol == 'all':
        oxidation_states = np.array([s.specie.oxi_state for s in cell.sites])
        ianion = set((oxidation_states < 0).nonzero()[0])
    else:
        ianion = set(cell.indices_from_symbol(anion_symbol))
    return ili, ianion, inotli


def anion_symbol(enegs, symbols):
    return symbols[np.argmax(enegs)]

    
def structure_trees(supercell_coords, anion_inds, li_inds, notli_inds):
    """Extract KDTrees for the following sublattices:
        - complete lattice
        - lithium sublattice
        - anion (as defined by most electronegative element) sublattice
        - all-but-lithium sublattice"""
    
    anion_coords = supercell_coords[anion_inds]
    li_coords = supercell_coords[li_inds]
    notli_coords = supercell_coords[notli_inds]

    struc_tree = KDTree(supercell_coords)
    li_tree = KDTree(li_coords)
    anion_tree = KDTree(anion_coords)
    notli_tree = KDTree(notli_coords)

    return struc_tree, anion_tree, li_tree, notli_tree

def average_atomic_volume(structure):
    return structure.volume / len(structure)


def li_neighbours(li_tree, supercell_tree, rcut):
    """Returns 2d NumPy array `li_neighbours` where `li_neighbours[i,:]` = list of indices of sites in `structure_tree`
    whose distance from `i`th lithium atom in `li_tree` is less than `rcut`."""
    return li_tree.query_ball_tree(supercell_tree, rcut)


def li_neighbours_unit_cell(li_neighbours, iunit, ili):
    iunit_li = iunit & ili
    return [li_neighbours[k] for k in iunit_li]

def avg_li_neighbour_count(li_neighbours_unit_cell):
    neighbour_counts = [len(neighb_list) for neighb_list in li_neighbours_unit_cell]
    return sum(neighbour_counts) / len(neighbour_counts)

def sdlc(li_neighbours):
    """Standard Deviation in Lithium neighbour Count."""
    neighbour_counts = [len(neighb_list) for neighb_list in li_neighbours]
    return np.std(neighbour_counts)


def bond_ionicities(bond_pairs, enegs):
    return np.array([np.abs(enegs[i] - enegs[j]) for i,j in bond_pairs])


def filter_bond_pairs(bond_pairs, ifilter):
    """Returns bond pairs to keep only bonds with at least one atom in a set of interest
      (e.g., atoms in central cell, Li atoms, etc.)."""
    i_in = np.array([i in ifilter for i in bond_pairs[:,0]])
    j_in = np.array([j in ifilter for j in bond_pairs[:,1]])

    ifiltered = (i_in + j_in).nonzero()[0]
    return bond_pairs[ifiltered,:]

def bond_ionicities(bonds, enegs_arr):
    ii, jj = bonds.T
    return np.abs(enegs_arr[ii] - enegs_arr[jj])

def anion_framework_coordination(anion_tree, ianion_unit_cell, rmax=15):
    dist_matrix = anion_tree.sparse_distance_matrix(anion_tree, rmax, output_type='coo_matrix').tocsr()
    dist_matrix.eliminate_zeros()
    #rnns = dist_matrix.min(axis=1, explicit=True).todense()[ianion_unit_cell]
    nb_coord = np.zeros(len(ianion_unit_cell))
    nn_dists = np.zeros(len(ianion_unit_cell))
    for k, i in enumerate(ianion_unit_cell):
        dists = dist_matrix.getrow(i).data
        rnn = np.min(dists)
        nb_coord[k] = (dists <= rnn + 1.0).sum()
        nn_dists[k] = rnn
    return np.mean(nb_coord), np.mean(nn_dists)

def avg_shortest_li_X_dist(li_tree, X_tree, ili_unit, rmax=5):
    """Computes average distance between Li atoms and some other type 'X' of atom.
    Average runs over Li atoms in unit cell."""
    li_X_dists = li_tree.sparse_distance_matrix(X_tree, rmax, output_type='coo_matrix').tocsr()
    li_X_dists.eliminate_zeros()
    rnn = li_X_dists.min(axis=1,explicit=True).toarray()
    return np.mean(rnn[ili_unit])


def effective_radii(tree, enegs_arr, symbols, radii_dict=RADII_DICT, rmax=5):
    dists = tree.sparse_distance_matrix(tree, rmax, output_type='coo_matrix').tocsr()
    dists.eliminate_zeros()
    inn = dists.argmin(axis=1, explicit=True)
    reff = np.zeros(enegs_arr.shape[0])
    for i,j in enumerate(inn):
        bond_ionicity = np.abs(enegs_arr[i] - enegs_arr[j])
        if bond_ionicity < 2:
            reff[i] = radii_dict[symbols[i]]['covalent radius']
        else:
            reff[i] = radii_dict[symbols[i]]['ionic radius']
    return reff 

def random_pts_central_cell(npts, lattice_vectors, rng):
    sample_pts = rng.random((3, npts)) + 1 #generate frac coords in central cell (i.e. between 1 and 2)
    #print('----- sample pts (frac) -----')
    #print(sample_pts)
    #print('--------------------')
    sample_pts = (lattice_vectors @ sample_pts).T #array of row vectors
    #print('----- sample pts (cart) -----')
    #print(sample_pts)
    #print('--------------------')
    return sample_pts

def pf_sample(tree, reff, sample_pts, n_iters, nb_nn=5):
    """Uses the quadrature method with random `sample_pts` to estimate the packing fraction of the
    unit cell whose atomic coordinates are stored in `tree` (KDTree).
    The packing fraction is approximated as the fraction of `sample_pts` who lie within the effective
    radius of at least in the cell. The logic is as follows for each point `x` in `sample_pts`, do: 
        1. Get the `nb_nn` nearest neighbours of `x`
        2. For each NN, check if `x` is within the effective radius
    This is not always guaranteed to give the right answer but if we `nb_nn` large enough, the error
    should be small."""

    npts_tree = tree.data.shape[0]
    if nb_nn > npts_tree:
        nb_nn = npts_tree
    
    dists, ii = tree.query(sample_pts, k=nb_nn)
    if ii.ndim == 1:
        dists = dists[:,None]
        ii = ii[:,None]

    #print(f'------ ii (shape = {ii.shape} ------')
    #print(ii)
    #print('--------------------')

    # nb of sampled points that fall within the effective radii of their neighbouring atoms
    reff_nn = np.zeros_like(dists)
    for k, inn in enumerate(ii):
        reff_nn[k,:] = np.array([reff[j] for j in inn])
    
    in_shell = np.any(dists < reff_nn, axis=1)
    nb_in_shell = in_shell.sum()
    return nb_in_shell / sample_pts.shape[0]
    
def packing_fraction(kdtree, lattice_vectors, reff, sample_increment=1000, tol=1e-2, seed=0):

    rng = np.random.default_rng(seed)
    sample = random_pts_central_cell(sample_increment, lattice_vectors, rng)

    n_iters = 1
    pf = pf_sample(kdtree, reff, sample, n_iters)
    converged = False 
    #print('Entering packing fraction loop...')
    while not converged:
        new_pts = random_pts_central_cell(sample_increment, lattice_vectors, rng)
        new_pf = pf_sample(kdtree, reff, new_pts, n_iters)
        old_pf = pf
        pf = (n_iters * pf + new_pf) / (n_iters + 1)
        n_iters += 1
        
        rel_diff = np.abs(pf - old_pf) / pf
        #print(f'{n_iters} --> pf = {pf} ;  rel_diff = {rel_diff}', flush=True)

        if rel_diff < tol:
            converged = True
    
    #print(f'Done! pf = {pf}')
    return pf

def normalize(v):
    return v / np.linalg.norm(v)

def angle(u,v):
    """Computes angle between two UNIT vectors."""
    dotp = np.clip(np.dot(u,v), -1, 1)
    return np.arccos(dotp)

def in_between_atoms(r_li1, r_li2, coords_supercell):
    """Returns indices of atoms in supercell whose projections on line separating Li atoms at
    positions `r_li1` and `r_li2 falls between those two points."""
    in_between = np.zeros(coords_supercell.shape[0],dtype='bool')
    u = normalize(r_li2 - r_li1)
    for k, r in enumerate(coords_supercell):
        v1 = normalize(r - r_li1)
        theta1 = angle(u, v1)
        v2 = normalize(r - r_li2)
        theta2 = angle(-u, v2)
        in_between[k] = ( (theta1 < (np.pi/2)) and (theta2 < (np.pi/2)) )
    return in_between.nonzero()[0]


def dist_from_line(u, r, p):
    """Returns distance between pt `r` and its orthogonal projection on line along direction `u`
    (unit vector) passing through point `p`."""
    v = r - p
    return np.linalg.norm(v - np.dot(v,u)*u)


def straight_line_path_analysis(li_tree, iunit_li_supercell, coords_supercell, reff, enegs_arr, rmax=5):
    li_coords = li_tree.data
    li_dists = li_tree.sparse_distance_matrix(li_tree,rmax,output_type='coo_matrix').tocsr()[iunit_li_supercell,:]
    li_dists.eliminate_zeros()

    li_nn_inds = li_dists.argmin(axis=1, explicit=True)
    li_nn_inds = np.array(li_nn_inds).reshape(-1) # flatten list of nn inds

    li_nn = li_coords[li_nn_inds, :]

    # Iterate over Li atoms in central cell
    path_widths = np.zeros(len(iunit_li_supercell))
    path_enegs = np.zeros(len(iunit_li_supercell))
    for n in range(len(iunit_li_supercell)):
        i = iunit_li_supercell[n]
        ri = li_coords[i]
        rj = li_nn[n]


        kk = in_between_atoms(ri, rj, coords_supercell)
        blocking_dist = np.inf
        for k in kk:
            r = coords_supercell[k]
            r_effective = reff[k]
            u = normalize(rj - ri)
            h = dist_from_line(u, r, ri)
            width = h - r_effective
            if width <= 0:
                blocking_dist = 0
                iblock = k
                continue
            if width < blocking_dist:
                blocking_dist = width
                iblock = k
        path_widths[n] = blocking_dist
        path_enegs[n] = enegs_arr[iblock]

    return np.mean(path_widths), np.mean(path_enegs)
           
 
class StructureFeatures:
    def __init__(self, structure, rcut=4.0, all_anions=False):
        self.structure = structure.copy()
        self.rcut = rcut
        unit_cell_frac_coords = structure.frac_coords

        supercell = structure.make_supercell((3,3,3), in_place=False)
        supercell_coords = np.array([s.coords for s in supercell.sites])
        frac_coords = supercell.frac_coords
        iunit = unit_cell_indices(frac_coords, unit_cell_frac_coords)

        symbols = [s.symbol for s in supercell.species]
        enegs_arr = np.array([s.X for s in supercell.species])
     

        if all_anions == True:
            anion = 'all' # include all negatively charged sites in anion sublattice
        else:
            anion = anion_symbol(enegs_arr, symbols) # include only most electronegative element in anion sublattice

        ili, ianion, inotli = partition_cell(supercell, anion)
        ili_unit = ili & iunit # indices of Li atoms in central cell



        inotli_unit = iunit - ili_unit # indices of non-Li atoms in central cell
        inotli_unit_l = list(inotli_unit)
        
        supercell_tree, anion_tree, li_tree, notli_tree = structure_trees(supercell_coords, list(ianion), list(ili), list(inotli))
        bond_pairs = supercell_tree.query_pairs(rcut,output_type='ndarray') # output ndarray to get an ordered list of pairs

        neighbours = supercell_tree.query_ball_tree(supercell_tree, rcut)
        #remove self from neighb list
        for k, neighbs in enumerate(neighbours):
            if k in neighbs:
                neighbs.remove(k)

        li_neighbours = [neighbours[k] for k in ili_unit] 
        #remove self from neighb list
        for k, neighbs in zip(ili_unit,li_neighbours):
            if k in neighbs:
                neighbs.remove(k)
            
        li_nb_neighbours = np.array([len(l) for l in li_neighbours])

        #unit_cell_bonds = filter_bond_pairs(bond_pairs, iunit)
        li_bonds = filter_bond_pairs(bond_pairs, ili_unit)
        #liX_bonds = filter_bond_pairs(li_bonds, inotli_unit)
        sublattice_bonds = filter_bond_pairs(bond_pairs, inotli_unit)

        # ionicities of all bonds in supercell containing exactly 1 Li atom in central cell
        #liX_bi = bond_ionicities(liX_bonds, enegs_arr)
        li_bi = bond_ionicities(li_bonds, enegs_arr)
        
        # ionicities of all bonds in supercell containing at least 1 non-Li atom in central cell
        sb_bi = bond_ionicities(sublattice_bonds, enegs_arr) 

        
        #nb_li_unit_cell = len(structure.indices_from_symbol('Li'))
        
        
        ili0, ianion0, inotli0 = partition_cell(structure, anion)
        iunit_li_supercell = unit_cell_indices(frac_coords[list(ili)], unit_cell_frac_coords[list(ili0)]) # indices of unit cell Li in array of Li atoms
        iunit_notli_supercell = unit_cell_indices(frac_coords[list(inotli)], unit_cell_frac_coords[list(inotli0)]) # indices of unit cell Li in array of Li atoms
        # notli_unit_tree = KDTree(supercell_coords[list(iunit_notli_supercell)])
        #print(f'iunit_li_supercell = {iunit_li_supercell}')
        iunit_li_supercell = list(iunit_li_supercell)

        lili_neighbours = li_tree.query_ball_tree(li_tree, rcut) # list of inds of Li atoms neighbouring other Li atoms, as indexed in global Li atom list
        #remove self from neighb list
        for k, neighbs in enumerate(lili_neighbours):
            if k in neighbs:
                neighbs.remove(k)
        #print(f'lili_neighbours = {lili_neighbours}')
        #print(f'len(lili_neighbours) = {len(lili_neighbours)}')
        lili_neighbours_unit = [lili_neighbours[k] for k in iunit_li_supercell] # same as above except each list corresponds to neighbs of Li atoms in unit cell (still global inds)
        nb_lili_bonds = [len(l) for l in lili_neighbours_unit]

        sublattice_neighbours = [len(neighbours[k]) for k in inotli_unit]

        anion_frac_coords = frac_coords[list(ianion)]
        iunit_anion_supercell = unit_cell_indices(anion_frac_coords, unit_cell_frac_coords[list(ianion0)])

        reff = effective_radii(supercell_tree, enegs_arr, symbols)
        #print('Effective radii:')
        #print(reff)


        lattice_vectors = structure.lattice.matrix.T

        nb_anion_unit_cell = len(ianion0)        

        ##########################################################
        #################### Compute features ####################
        ##########################################################

        self.aav = average_atomic_volume(structure)
        self.pf = packing_fraction(supercell_tree, lattice_vectors, reff)

        # Li-only features
        self.lnc = np.mean(li_nb_neighbours) # Li neighbour count
        self.sdlc = np.std(li_nb_neighbours) # std dev of Li neighbour count
        # self.lbi = np.sum(li_bi)/(li_bi.shape[0]-1)
        self.lbi = np.mean(li_bi)
        self.sdli = np.std(li_bi)
        self.llb = sum(nb_lili_bonds) / len(nb_lili_bonds)
        self.llsd = avg_shortest_li_X_dist(li_tree, li_tree, iunit_li_supercell)

        # Sublattice features (i.e. all atoms except Li)
        self.sbi = np.mean(sb_bi)
        self.snc = sum(sublattice_neighbours) / len(sublattice_neighbours)
        self.ens = np.mean(enegs_arr[inotli_unit_l])
        self.spf = packing_fraction(notli_tree, lattice_vectors, reff[list(inotli)])

        # Anion features (most electronegative species)
        self.afc, self.aasd = anion_framework_coordination(anion_tree, iunit_anion_supercell)
        self.vpa = structure.volume / nb_anion_unit_cell
        self.lasd = avg_shortest_li_X_dist(li_tree, anion_tree, iunit_li_supercell)
        #self.lasd = avg_shortest_li_X_dist(li_tree, anion_tree, ili_unit_l)

        # Straight line path features
        self.slpw, self.slpe = straight_line_path_analysis(li_tree, iunit_li_supercell, supercell_coords, reff, enegs_arr)

        # Ratio features
        self.rbi = self.lbi / self.sbi
        self.rnc = self.lnc / self.snc

    def feature_vector(self):
        """Puts all features in a vector of floats. These should be shuffled randomly (consistently
        across samples) during production runs."""
        out = np.zeros(20)
        
        out[0] = self.aav
        out[1] = self.sdlc
        out[2] = self.sdli
        out[3] = self.lbi
        out[4] = self.lnc
        out[5] = self.llb
        out[6] = self.sbi
        out[7] = self.snc
        out[8] = self.afc
        out[9] = self.aasd
        out[10] = self.vpa
        out[11] = self.lasd
        out[12] = self.llsd
        out[13] = self.ens
        out[14] = self.pf
        out[15] = self.spf
        out[16] = self.slpw
        out[17] = self.slpe
        out[18] = self.rbi
        out[19] = self.rnc

        return out
                
    
    def feature_dict(self):
        return {'AAV': self.aav,
                'SDLC': self.sdlc,
                'SDLI': self.sdli,
                'LBI': self.lbi,
                'LNC': self.lnc,
                'LLB': self.llb,
                'SBI': self.sbi,
                'SNC': self.snc,
                'AFC': self.afc,
                'AASD': self.aasd,
                'VPA': self.vpa,
                'LASD': self.lasd,
                'LLSD': self.llsd,
                'ENS': self.ens,
                'PF': self.pf,
                'SPF': self.spf,
                'SLPW': self.slpw,
                'SLPE': self.slpe,
                'RBI': self.rbi,
                'RNC': self.rnc}
