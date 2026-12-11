from pathlib import Path
import numpy as np
from ase.io import read
from md_run_status_check import ( 
    MDRunStatusCheck, 
    rmsd,
    TRAJ_FREQ_NVT,
    LOG_FREQ
    )


"""
This class is meant to be a more robust version of Pablo's 3_extract_position_energies.py script.
It's main function is to parse the log and trajectory files of a MD simulation to:

    1) store the trajectories of the Li, cation, and anion sublattices separately
    2) store the information from the logfile in a JSON file

This way of storing the MD data makes it easier to process for the next step of our analysis, which
computes the diffusion coefficient (and its associated goodness of fit).

The main 'value added' of this module, relative to Pablo's is that it handles outputs from crashed runs
properly (i.e. deletes duplicate frames from restatrts, ignores log lines corresponding to 'forgotten'
frames).
"""

####################################################################################################
# Useful constants
####################################################################################################
ANALYSIS_DIR = Path('/gpfs/groups/gc098/yy1098/ML_IONIC_CONDUCTIVITY_step8/MD_ANALYSIS')
DIFFUSING_SPECIES = 'Li'
OXYHALIDES = {'F', 'Cl', 'Br', 'I', 'O'}
####################################################################################################
# Useful functions
####################################################################################################
def species_indices(atoms):
    Natoms = len(atoms)
    Li_mask = np.zeros(Natoms, dtype='bool')
    anion_mask = np.zeros(Natoms, dtype='bool')
    cation_mask = np.zeros(Natoms, dtype='bool')
    for i, symbol in enumerate(atoms.symbols):
        if symbol == DIFFUSING_SPECIES:
            Li_mask[i] = True
        elif symbol in OXYHALIDES:
            anion_mask[i] = True
        else:
            cation_mask[i] = True
    return Li_mask, anion_mask, cation_mask
####################################################################################################
class MDRunParser(MDRunStatusCheck):
    def __init__(self, mat_id, T):
        super().__init__(mat_id, T)
        self.analysis_dir = ANALYSIS_DIR / f'mat_id-{mat_id}' / f'{T}K'
        Path.mkdir(self.analysis_dir, exist_ok=True, parents=True)
    
    def log_data(self, to_disk=True):
        """Save log data to NPY files, while trimming 'forgotten' frames."""

        lines_per_save = round(TRAJ_FREQ_NVT / LOG_FREQ) # number of log lines between saved frames
        buffer_T = []
        buffer_Etot = []
        
        T = []
        Etot = []        

        counter = 0
        for line in self.logfile.open('r'):
            if not line[0].isdigit(): # if line starts with a letter (i.e. 'Time[ps]'), then simulation has crashed
                # purge the buffers to avoid saving log data from frames that will not appear in the traj file
                buffer_T = []
                buffer_Etot = []
                counter = 0
            else:
                line_dat = [float(x) for x in line.strip().split()]
                line_T = line_dat[-1]
                line_Etot = line_dat[1]
                buffer_T.append(line_T)
                buffer_Etot.append(line_Etot)
                counter += 1
            
            if counter == lines_per_save:
                T.extend(buffer_T)
                Etot.extend(buffer_Etot)
                buffer_T = []
                buffer_Etot = []
                counter = 0

        if to_disk:
            np.save(self.analysis_dir / 'temperature_K.npy', T)
            np.save(self.analysis_dir / 'Etot_eV.npy', Etot)
        
        return T, Etot
    
    
    def extract_separate_trajs(self, rmsd_tol=1e-9, to_disk=True):
        full_traj = read(self.rundir / 'md.lammpstrj', index=':')
        Li_mask, anion_mask, cation_mask = species_indices(full_traj[0])
        frame = full_traj[0]

        Li_pos = np.zeros((len(full_traj), Li_mask.sum(), 3))
        anion_pos = np.zeros((len(full_traj), anion_mask.sum(), 3))
        cation_pos = np.zeros((len(full_traj), cation_mask.sum(), 3))

        Li_pos[0,:,:] = frame.positions[Li_mask] 
        anion_pos[0,:,:] = frame.positions[anion_mask]
        cation_pos[0,:,:] = frame.positions[cation_mask]
        prev_frame = frame

        k = 1
        for frame in full_traj[1:]:
            # skip duplicate frames (caused by restarts)
            rms_dist = rmsd(frame.positions, prev_frame.positions)
            if rms_dist < rmsd_tol:
                continue
            Li_pos[k,:,:] = frame.positions[Li_mask] 
            anion_pos[k,:,:] = frame.positions[anion_mask]
            cation_pos[k,:,:] = frame.positions[cation_mask]

            prev_frame = frame
            k+=1
        
        # trim extra slots in position arrays (allocated before knowing nb of duplicate frames)
        Li_pos = Li_pos[:k,:,:]
        anion_pos = anion_pos[:k,:,:]
        cation_pos = cation_pos[:k,:,:]

        if to_disk:
            np.save(self.analysis_dir / 'Li_pos.npy', Li_pos)
            np.save(self.analysis_dir / 'anion_pos.npy', anion_pos)
            np.save(self.analysis_dir / 'cation_pos.npy', cation_pos)
        
        return Li_pos, anion_pos, cation_pos

        

if __name__ == "__main__":
    # from tqdm import tqdm
    from time import perf_counter
    from md_run_status_check import get_candidate_ids


    mat_ids = get_candidate_ids()
    T = 300

    for mat_id in mat_ids:
        print(f'***** {mat_id = } *****', flush=True)
        mdparse = MDRunParser(mat_id, 300)
        log_start = perf_counter()
        mdparse.log_data()
        log_end = perf_counter()
        print(f'Parsing log data took = {log_end - log_start} seconds', flush=True)
        cation_posfile = mdparse.analysis_dir / 'cation_pos.npy'
        if not cation_posfile.exists():
            traj_start = perf_counter()
            mdparse.extract_separate_trajs()
            traj_end = perf_counter()
            print(f'Processing MD traj took = {traj_end - traj_start} seconds', flush=True)