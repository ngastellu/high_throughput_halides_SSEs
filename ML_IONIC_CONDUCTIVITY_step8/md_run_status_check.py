import time
import subprocess as sbp
from pathlib import Path
import numpy as np
from tqdm import tqdm
from ase.io import Trajectory
from pymatgen.io.ase import AseAtomsAdaptor
from universal_structure_opener import structure_opener

"""
For a given MD run, checks if the NVT trajectory contains over the required nb of frames (5001).
If it does, it tries to determines if it contains a contiguous set of frames (i.e. a consistent trajectory) 
with the required number of frames.

If no md.logfile/traj is found, it does a similar verification of md_npt.logfile/traj, 
but accounts for the fact that it should contain 10 extra frames of NpT run.
(This is because in an earlier, buggy version of my MD pipeline code, the NVT outputs
got written to the same files as the NpT.)

The `MDRunStatusCheck` class encapsulates the relevant data of each MD run (characterised by a mat_id and temperature)
in a single object. The class' driver method is `check`, which associates returns a string called `status`.
Here are the different possible meanings of the `status` string:
    - 'still_running'
    + 'crashed'
    - 'done'
    - 'done_but_still_running': sim still running, but we already have enough frames (i.e. > 1ns)
    + 'inconsistent_traj': last crashed frame and 1st restart frame do not match somewhere in the run
    + 'done_over_max': sim finished running successfully, but has more frames than expected max
    + 'unreadable_trajfile'
    + 'no_trajfile_found'
    + 'weird_restart': Function that determines whether run was restarted encountered unexpected conditions
    + 'undetermined_md_type'

The status string can optionally contain '_combined_outputs_' substring in the case of runs with 
combined NpT/NVT output files. All status strings will have a suffix 'NpT' or 'NVT' which corresponds
to the most recent simulation type of the MD run at hand.

!!! All lines in the above list starting with '+' correspond to statuses requiring a deeper inspection. !!!

The main conceptual difficulty to deal with here is the difference between restarted runs and runs
that finished in one shot. Restarted runs that finished successfully will always have more frames
than expected, owing to the duplication of frames upon restarting the simulation.
"""


# --------------------------------------------------
# Useful constants
# ----------------------------------------------------------------------
CURRENT_DIR= Path('/gpfs/groups/gc098/yy1098/ML_IONIC_CONDUCTIVITY_step8')
MD_DIR = CURRENT_DIR / 'M3GNet-PES_633-Berendsen-Langevin-500k_steps'
STTS_DIRECTORY = CURRENT_DIR.parent / 'Structures_ranked_ML'

RELAXER_MLIP = 'MACE-OMAT'

TIMESTEP = 0.002
SIM_LENGTH_NPT = 20
SIM_LENGTH_NVT = 1000
TRAJ_FREQ_NPT = 1000
TRAJ_FREQ_NVT = 100
LOG_FREQ = 10

oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
# ----------------------------------------------------------------------
# Helper functions for the MDRunStatusCheck class
# ----------------------------------------------------------------------
def get_candidate_ids():
    candidates_file = CURRENT_DIR / '399_candidates_nico.txt'
    mat_ids = [int(l.strip()) for l in candidates_file.open('r') if len(l.strip()) > 0]
    return mat_ids

def load_supercell_from_relaxed(mat_id):
    # Load the ML relaxed structure
    stt = structure_opener(filename=str(STTS_DIRECTORY / f'{RELAXER_MLIP}_{mat_id}-structure-relaxed.txt.gz'),oxidation_dict=oxidation_dict)[0]
    # Make a supercell
    stt = stt.make_supercell([6,3,3])
    # Transform pymatgen.Structure to ase.Atoms
    ase_adaptor = AseAtomsAdaptor()
    atoms = ase_adaptor.get_atoms(stt)
    return atoms

def load_trajectory(trajfile, retries=5, delay=2):
    for attempt in range(retries):
        try:
            return Trajectory(trajfile)
        except ValueError:
            if attempt < retries - 1:
                time.sleep(delay) 
            else:
                print(f"Unreadable trajfile: {trajfile}")
                return None

def check_still_running(logfile, delay_tol=30):
    # Last write to logfile gives us a better estimate of whether trajectory
    # is still unfolding, since it gets updated much more frequently.
    current_time = time.time()
    last_update_time = logfile.stat().st_mtime 
    
    # If last write to logfile was less than `delay_tol` seconds ago, assume the
    # MD is still running.
    return (abs(current_time - last_update_time) < delay_tol)

def get_last_time_logfile(logfile):
    if not logfile.exists():
        print(f'[get_last_time_logfile] File {logfile} not found! Returning 0.')
        return 0
    out = sbp.run(["tail", "-n", "1", logfile], stdout=sbp.PIPE, text=True).stdout.split()[0]
    try:
        return float(out)
    except ValueError as e:
       return None 

def check_consistent_restart(traj, irestart):
    """Checks if the 1st frame of a restarted traj is identical to the last saved frame before the traj crashed,
    for each restart."""
    try:
        return np.all([same_configuration(traj[i], traj[i+1]) for i in irestart])
    except Exception as e:
        print(e)
        print(irestart)
        return None

def same_configuration(atoms1, atoms2, use_rmsd=True, rmsd_tol=1e-9, atol=1e-9, rtol=1e-5):
    if use_rmsd == True:
        try:
            rmsdists = rmsd(atoms1.positions, atoms2.positions)
            return rmsdists < rmsd_tol
        except Exception as e:
            print(e, flush=True)
            return False
    else:
        try:
            return np.allclose(atoms1.positions, atoms2.positions, rtol=rtol, atol=atol)
        except Exception as e:
            print(e, flush=True)
            return False

def rmsd(pos1, pos2):
    return np.sqrt(np.mean(np.linalg.norm(pos1 - pos2,axis=1)**2))

def duplicate_frames_mask(traj, rmsd_tol=1e-9):
    rmsds = np.array([rmsd(traj[i].positions, traj[i+1].positions) for i in tqdm(range(len(traj)-1))])
    return rmsds < rmsd_tol
# ----------------------------------------------------------------------
class MDRunStatusCheck:
    def __init__(self, mat_id, T):
        self.mat_id = mat_id
        self.T = T
        rundir = MD_DIR / f'mat_id-{mat_id}' / f'{T}K'
        self.rundir = rundir

        nvt_trajfile = rundir / 'md.traj'
        nvt_logfile = rundir / 'md.logfile'
        npt_trajfile = rundir / 'md_npt.traj'
        npt_logfile = rundir / 'md_npt.logfile'
        if nvt_trajfile.exists():
            self.prefix = 'md'
            self.trajfile = nvt_trajfile
            self.logfile = nvt_logfile
        elif npt_trajfile.exists():
            self.prefix = 'mp_npt'
            self.trajfile = npt_trajfile
            self.logfile = npt_logfile
        else:
            self.prefix = None
            self.trajfile = None
            self.logfile = None

    def check_status(self):
        """Main function of this class. See explanation at the top of this file."""
        logfile = self.logfile
        trajfile = self.trajfile

        if trajfile is None:
            status = 'no_trajfile_found'
            return status

        traj = load_trajectory(trajfile) 
        if traj is None:
            status = 'unreadable_trajfile'
            return status
        
        still_running = check_still_running(logfile)
        
        self.nframes_saved = len(traj) #total nb of frames saved

        restart_check_out = self.restart_frame_indices()
        if restart_check_out is None:
            status = 'weird_restart'
            return status
        else:
            irestart_npt, irestart_nvt = restart_check_out
        
        md_type = self.determine_md_type()
        if md_type is None:
            print('Unable to determine MD type.')
            status = 'undetermined_md_type'
            return status
        else:
            self.md_type = md_type

        # Was the run restarted?
        irestart = np.hstack((irestart_npt, irestart_nvt))
        if irestart.size == 0:
            status = self.norestart_status(still_running) 
            return status
        
        # Were the restarts consistent?
        consistent_traj = check_consistent_restart(traj, irestart)
        if not consistent_traj:
            status = 'inconsistent_traj'
            return status
        
        status = self.restarted_status(irestart_npt, irestart_nvt, still_running)
        return status
    
    def crash_points(self, logfile=None):
        """Parses the logfile to determine: 
            * the time points where the simulation crashed; 
            * the number of steps ran between each restart"""
        if logfile is None:
            logfile = self.logfile

        out = sbp.run(["grep", "-B", "1" ,"Time", logfile], stdout=sbp.PIPE, text=True).stdout.split('\n')
        crash_times = np.array([float(l.split()[0]) for l in out if (len(l) > 0 and l[0].isdigit())])

        if len(crash_times) == 0:
            self.crash_steps = np.array([])
            return np.array([]), np.array([])
        
        crash_steps = (crash_times / TIMESTEP).astype('int') # number of steps done between each crash, neglecting init frames

        self.crash_steps = crash_steps
        return crash_times, crash_steps

         
    def restart_frame_indices(self, logfile=None):
        """Determines indices of frames in the logfile where the simulation crashed, and the indices of their associated 'restart frames' in the
        trajectory file.
        
        Here, we define restart frames as the LAST FRAMES before each crash."""

        crash_times, crash_steps = self.crash_points(logfile=logfile)

        prefix = self.prefix
        if prefix == 'md':
            irestart_nvt = np.cumsum(crash_steps) // TRAJ_FREQ_NVT
            irestart_nvt += np.arange(irestart_nvt.size)  # add offsets due to duplicate frames
            irestart_nvt += 1 # add offset due to initial frame
            irestart_npt = np.array([])
        elif prefix == 'md_npt':
            try:
                end_npt = (crash_times == SIM_LENGTH_NPT).nonzero()[0][0]
                npt_crash_steps = crash_steps[:end_npt+1] # add +1 to include step corresponding to end_npt (part of the NPT run)
                irestart_npt = np.cumsum(npt_crash_steps) // TRAJ_FREQ_NPT
                irestart_npt += np.arange(irestart_npt.size)  # add offsets due to duplicate frames
                irestart_npt += 1 # add offset due to initial frame
                nframes_npt = irestart_npt[-1] 

                nvt_crash_steps = crash_steps[end_npt+1:]
                irestart_nvt = np.cumsum(nvt_crash_steps) // TRAJ_FREQ_NVT + nframes_npt
                irestart_nvt += np.arange(irestart_nvt.size)  # add offsets due to duplicate frames
                irestart_nvt += 1 # add initial frame of NVT run


                # irestart = np.hstack((irestart_npt, irestart_nvt))
    # Handle case where no clean break between NpT and NVT runs is found
            except IndexError:
                print(f'No clean break found between NpT and NVT in {logfile = }')
                print('Checking if we are dealing with a crashed NpT-only run...', end=' ')
                is_npt = self.check_logtraj_consistency(TRAJ_FREQ_NPT)
                if is_npt:
                    print('We are!')
                    irestart_npt = np.cumsum(crash_steps) // TRAJ_FREQ_NPT
                    irestart_npt += np.arange(1,irestart_npt.size+1)  # add offsets due to duplicate frames
                    irestart_npt += 1 # add offset due to initial frame
                    irestart_nvt = np.array([])
                    # nframes_npt = irestart[-1]
                else:
                    print('We are not.')
                    print(f'Checking if we are dealing with a completely overwritten NpT-by-NVT run...', end=' ')
                    is_nvt = self.check_logtraj_consistency(TRAJ_FREQ_NVT)
                    if is_nvt:
                        print('We are!')
                        irestart_nvt = np.cumsum(crash_steps) // TRAJ_FREQ_NVT
                        irestart_nvt += np.arange(irestart_nvt.size)  # add offsets due to duplicate frames
                        irestart_nvt += 1 # add offset due to initial frame
                        irestart_npt = np.array([])
                        # nframes_npt = 0
                    else:
                        print('We are not. Weird.')
                        print(
                            """We might be dealing with a mixed NpT-NVT run, where then NpT run crashed, was restarted and finished
                            normally. In this scenario, the actual NpT simulation ran for 20ps, but not in a single shot.
                            This is why the logfile does not contain a line where the time column is '20.000'."""
                            )
                        return None
        else:
            print(f'[restart_frame_indices] Unrecognized {prefix =}')
            return None
        
        return irestart_npt.astype('int'), irestart_nvt.astype('int')
    
    def nb_relevant_frames(self, nframes_saved, irestart_npt, irestart_nvt):
        """Counts the number of unique and relevant dynamics frames in a trajectory by assuming that every 
        restart adds one duplicate frame (1st post-restart frame is the same as the last pre-restart frame), 
        and by neglecting the initial frame of the trajectory.
        
        Operates under the assumption of consistent restarts; so if trajectory under consideration contains both NpT and NVT,
        we only care about the number of NVT frames, because that will be the true indicator the run's progress 
        (we assume the NpT that preceded the NVT ran normally).
        
        To ensure this assumption is correct make sure to call this AFTER having called `check_consistent_restart`.
        """

        if self.md_type == 'NVT':
            return nframes_saved - irestart_nvt.size - irestart_npt.size - 1 # remove duplicate frames for each restart and init frame
                
        if self.md_type == 'NpT':
            assert irestart_nvt.size == 0, f"!!! Inconsistency we have {self.md_type = }, yet {irestart_nvt = }"
            return nframes_saved - irestart_npt.size - 1 

# ----------------------------------------------------------------------------------------------------------------------------
# Functions to determine if run is consistent with NVT- or NpT-type runs
# ----------------------------------------------------------------------------------------------------------------------------
    def nb_expected_frames(self, last_logged_time, traj_freq):
        """Deduces the number of saved frames that should be found in the trajfile given
        the restart points in the logfile."""
        nframes = round(last_logged_time / TIMESTEP) // traj_freq # nb of frames saved between last crash and most recent time
        print(f'nframes before restart/initial frame correction = {nframes}')
        print(f'{self.crash_steps = }')
        if self.crash_steps.size > 0:
            nframes += (self.crash_steps // traj_freq).sum() # sum over nb of frames saved between each crash
            nframes += self.crash_steps.size # add 1 copied frame per restart
        nframes += 1 # add initial frame
        print(f'Final expected {nframes = }')
        print(f'{self.nframes_saved = }')
        return nframes
    
    def check_logtraj_consistency(self, traj_freq):
        """Checks if the number of saved frames in a trajectory file is consistent with its associated logfile."""
        last_logged_time = get_last_time_logfile(self.logfile)
        nframes_expected = self.nb_expected_frames(last_logged_time, traj_freq)
        return nframes_expected == self.nframes_saved
    
    def determine_md_type(self):
        is_NVT = self.check_logtraj_consistency(TRAJ_FREQ_NVT)
        is_NpT = self.check_logtraj_consistency(TRAJ_FREQ_NPT)
        if is_NVT == is_NpT:
            print(f'!!! Run described by {self.logfile} satisfies two confliciting conditions: {is_NpT = } and {is_NVT = }')
            return None
        elif is_NVT:
            return 'NVT'
        else:
            return 'NpT'
# ----------------------------------------------------------------------------------------------------------------------------
# Auxiliary functions to determine run status under different conditions
# ----------------------------------------------------------------------------------------------------------------------------
    def norestart_status(self, still_running):
        """Determines status of MD run where no restart was found."""
        nframes_relevant = self.nframes_saved - 1 
        return self._get_status(nframes_relevant, still_running)
     
    def restarted_status(self, irestart_npt, irestart_nvt, still_running):
        nframes_relevant = self.nb_relevant_frames(self.nframes_saved, irestart_npt, irestart_nvt)
        return self._get_status(nframes_relevant, still_running)
        
    
    def _get_status(self, nframes_relevant, still_running):
        md_type = self.md_type
        if md_type == 'NVT' and self.prefix == 'md_npt':
            single_file_label = '_single_file_'
        else:
            single_file_label = ''
        if md_type == 'NVT':
            nframes_max = round(SIM_LENGTH_NVT / TIMESTEP) // TRAJ_FREQ_NVT # focus only on relevant frames; omit frame 0 
        if md_type == 'NpT':
            nframes_max = round(SIM_LENGTH_NPT / TIMESTEP) // TRAJ_FREQ_NPT # focus only on relevant frames; omit frame 0 

        if still_running:
            if nframes_relevant < nframes_max:
                status = 'still_running'
            else:
                status = 'done_but_still_running'
        else:
            if nframes_relevant < nframes_max:
                status = 'crashed'
            elif nframes_relevant == nframes_max:
                status = 'done'
            else:
                status = 'done_over_max'
        
        status = status + single_file_label + f'_{self.md_type}'
        return status

# ----------------------------------------------------------------------------------------------------------------------------
# Functions to determine if NpT equilibration was actually used for NVT sims
# ----------------------------------------------------------------------------------------------------------------------------
    def get_frame0_nvt_mixed_run(self, traj, irestart_npt):
        """Returns the initial frame of the NVT portion of mixed NpT-NVT trajectory."""
        return traj[irestart_npt[-1]+1]

    def compare_frame0_NpT_NVT(self):
        nvt_log = self.rundir / 'md.logfile'

        initial_supercell = load_supercell_from_relaxed(self.mat_id)

        if nvt_log.exists():
            frame0_nvt = Trajectory(self.rundir / 'md.traj')[0]
            frame0_npt = Trajectory(self.rundir / 'md_npt.traj')[0]
            if not same_configuration(frame0_npt, initial_supercell):
                return 'NpT_bad_start'
            if same_configuration(frame0_nvt, frame0_npt):
                return 'same_as_relaxed'
            else:
                return 'situation_normal'
        else:
            if self.logfile is None:
                return 'no_log_found'

            restart_check_out = self.restart_frame_indices() # do this here to access self.crash_steps
            if restart_check_out is None:
                return 'weird_restart'
            traj = Trajectory(self.rundir / 'md_npt.traj')
            self.nframes_saved = len(traj) - 1 # need this to check logtraj consistency
            
            # 1. Are we dealing with a NpT-only run? (simplest and best case)
            if self.check_logtraj_consistency(TRAJ_FREQ_NPT): 
                frame0_npt = traj[0]
                if not same_configuration(frame0_npt, initial_supercell):
                    return 'NpT_bad_start'
                else:
                    return 'pure_NpT'
            
            # 2. Are we dealing with a NVT-only run? (slightly more complicated)
            # If yes, check if first frame is the same as the ML-relaxed stt
            if self.check_logtraj_consistency(TRAJ_FREQ_NVT):
                frame0 = traj[0]
                if same_configuration(frame0, initial_supercell):
                    return 'pure_NVT_same_as_relaxed'
                else:
                    return 'pure_NVT_situation_normal'
            
            # 3. We are dealing with a mixed NpT-NVT run. (Messy and complicated)
            irestart_npt, irestart_nvt = restart_check_out
            frame0_npt = traj[0]
            if not same_configuration(frame0_npt, initial_supercell):
                return 'NpT_bad_start'

            frame0_nvt = self.get_frame0_nvt_mixed_run(traj, irestart_npt)
            if same_configuration(frame0_npt, frame0_nvt):
                return 'mixed_NVT_same_as_relaxed'
            else:
                return 'mixed_NVT_situation_normal' 

# ----------------------------------------------------------------------------------------------------------------------------
# RMSD-based way of assessing progress of MD simulation
# ----------------------------------------------------------------------------------------------------------------------------
    def count_unique_frames(self, traj=None):
        if traj is None:
            traj = load_trajectory(self.trajfile)
        nduplicates = duplicate_frames_mask(traj).sum()
        return len(traj) - nduplicates
    
    def check_status_rmsd(self):
        """Counts number of actual frames have been saved."""
        logfile = self.logfile
        trajfile = self.trajfile

        if trajfile is None:
            status = -2 # No trajfile found
            return status

        traj = load_trajectory(trajfile) 
        if traj is None:
            status = -1 # unreadable trajfile
            return status
        
        status = self.count_unique_frames(traj=traj)
        return status

# ----------------------------------------------------------------------------------------------------------------------------
# Monitor progress of ongoing restarted NVT MD run
# ----------------------------------------------------------------------------------------------------------------------------
    def reset_step(self):
        """Returns the step number from which a restarted NVT run was restarted."""
        _, crash_steps = self.crash_points()
 
        if crash_steps.size == 0:
            return 0 # if no crashes detected, the nb of steps of the restarted run will only depend on the last logged time

        reset = (crash_steps[0] // TRAJ_FREQ_NVT)*TRAJ_FREQ_NVT
        for c in crash_steps[1:]:
            reset = ((reset + c)//TRAJ_FREQ_NVT)*TRAJ_FREQ_NVT
        return reset
    
    def total_steps_ran(self, logfile=None):
        """Logfile-based counting of the number of steps ran by MD sim, accounting for restarts.
        The main idea here is that between each restart, only the number of steps that lead to a saved
        frame in the trajfile actually counts; everything else gets 'forgotten' upon restarting the sim."""
        if logfile is None:
            logfile = self.logfile
        if self.logfile is None:
            return 0 # True only if no logile is found (i.e. run has not yet started)
        
        nsteps_saved_before_restart = self.reset_step() # Number of steps ran before last restart, ignoring unsaved steps
        last_logged_time = get_last_time_logfile(self.logfile)
        nsteps_current_run = round(last_logged_time/TIMESTEP)
        return nsteps_saved_before_restart + nsteps_current_run
        
    
    def steps_to_go(self):
        nsteps_total = round(SIM_LENGTH_NVT/TIMESTEP) 
        nsteps_ran = self.total_steps_ran()

        return nsteps_total - nsteps_ran

#------------------------------ end of MDRunStatusCheck class definition ------------------------------

#------------------------------ MAIN ------------------------------
if __name__ == "__main__":
    import sys
    from datetime import datetime
    import pandas as pd
    from tqdm import tqdm
    

    mat_ids = get_candidate_ids()
    T = sys.argv[1]

    output_dir = CURRENT_DIR / 'status_check_CSVs'
    Path.mkdir(output_dir, exist_ok=True)
    

    check_results = {}

    # for mat_id in tqdm(mat_ids):
    for mat_id in mat_ids:
        print(f'\n-- {mat_id} --', flush=True)
        md_run_check = MDRunStatusCheck(mat_id, T)
        status = md_run_check.check_status()
        check_results[mat_id] = status
    
    time_label = datetime.now().strftime("%Y-%m-%d_%H:%M")
    df = pd.DataFrame(list(check_results.items()), columns=['mat_id', 'status'])
    df.to_csv(output_dir / f'{T}K_{time_label}.csv', index=False)