from pathlib import Path
import numpy as np
import pandas as pd

from diffusivity_analyzer import DiffusivityAnalyzerNico

"""The MDRunAnalysis class packages all of the MD data necessary
to estimate the ionic conductivity from a single MD simulation.

ALL TIMES IN THIS FILE ARE IN fs."""

####################################################################################################
# Global constants 
####################################################################################################
# Directories
MAIN_DIR = Path('/gpfs/groups/gc098/yy1098/ML_IONIC_CONDUCTIVITY_step8')
MSD_DIR = MAIN_DIR / 'MD_ANALYSIS'
#################################################################
# MD params
DT_LOG = 20 # 20fs/line = log_period * time_step = 10steps/line * 2fs/step
DT_TRAJ = 200 # 200fs/frame = traj_period * time_step = 100steps/frame * 2fs/step
PATIENCE_FOR_START_TIME = 3 # useful for part 1): patience
DIFF_SCALING = 1.2 # scaling imprecision for energy differences 
MAX_START_TIME = 50000 # 50ps
####################################################################################################
# Parameters for MSD fitting using He-Mo's method
HE_MO_MSD_FIT_ARGS = {'lower_bound_factor': 0.5,
                      'upper_bound_factor': 0.5,
                      'minimum_msd_diff': 4.5}

####################################################################################################
# Time point <---> index conversion functions
####################################################################################################
def time2log_index(t, dt_log=DT_LOG):
    """Function which converts a time in fs to the index of its corresponding
    element in the log file data."""
    return round(t // dt_log) # fs / (fs/line) = line

def time2frame_index(t, dt_traj=DT_TRAJ):
    """Function which converts a time in fs to the index of its corresponding
    element in the log file data."""
    return round(t // dt_traj) # fs / (fs/frame) = frame
####################################################################################################
# Function to find first time point corresponding to equilibrated trajectory
####################################################################################################
def get_start_time(dat, reference_time=900000, max_start_time=MAX_START_TIME):
    """Determines the beginning of the equilibrated portion of the trajectory: `t_start`.
    
    KEY ASSUMPTION: all systems will be equilibrated after `reference_time` fs have elapsed.

    We use the physical quantity stored in `dat` (either Etot or temperature) of the log file to establish the equilibration
    of the system.
    We average deviations from the mean of `reference_field` over time intervals of 20ps surrounding various time points `t`. 
    If these mean deviations are less than those between [reference_time - 10ps ; reference_time + 10ps], we assume the system
    is equilibrated at time `t`.
    The start time is then given by the earliest value of `t` such that the equilibration criterion is met for 20ps (+/- 10ps) intervals
    around t_start, t_start+20ps, ..., t_start+(PATIENCE_FOR_START_TIME-1)*20ps.

    We then use this value of `t_start` to fit the MSD of Li atoms over the time interval [t_start; t_final] (where t_final is the
    final logged time of the MD simulation).
    
    To avoid fitting over time interval that is too short, we constrain: `t_start <= max_start_time`.
    """
    
    index_increment = time2log_index(10000)
    
    # Reference at 900ps
    start = time2log_index(reference_time)
    # Take a slice of 20ps: 890ps-910ps
    data = dat[start-index_increment:start+index_increment]
    # Take the average value of energy from 890ps-1000ps
    fit = np.mean(dat[start-index_increment:])
    # Reference treshold for the sum of residuals
    reference = np.sum(np.abs(data-fit))

    # Loop from 10ps to 125ps, by steps of 2ps (taking ranges of 20ps = [x-10ps,x+10ps])
    count_ok = []
    start_time = np.inf # assign some value to start_time in case algorithm fails
    for i in range(10000,max_start_time,2000):
        start = time2log_index(i)
        # Take a 20ps centered at start then calculate its sum of residuals with respect to our reference
        data = dat[start-index_increment:start+index_increment]
        fit = np.mean(dat[start-index_increment:])
        sum_residuals = np.sum(np.abs(data-fit))
        # If sum of residuals below threshold * scaling imprecision, start patience
        if sum_residuals < DIFF_SCALING * reference:
            count_ok.append(i)
        # Else reset patience
        else:
            count_ok = []
        # If patience is reached, stop the algorithm
        if len(count_ok) == PATIENCE_FOR_START_TIME:
            start_time = count_ok[0]+10000 # QNico why are we adding 10000 here?
            #print(f'Start time was determined to be {start_time} fs.')
            break
    # Save the start_time
    start_time = min((max_start_time, start_time)) # NICO: start time must be at most max_start_time
    return start_time
####################################################################################################
# Drift functions
####################################################################################################
def drift_correction(traj, drift):
    """Removes the center of mass from each frame of traj.
    `traj` has shape (Nframes, Natoms, 3) and `drift` has (Nframes, 3) (average of all positions for each frame)."""
    return traj - drift[:,None,:] # add axis to drift to allow proper broadcasting between the two arrays
####################################################################################################
# Miscellaneous
def get_llsd(mat_id):
    print(f'[get_llsd] {mat_id = }')
    features_csv_path = '/gpfs/groups/gc098/yy1098/DIMENSIONALITY_REDUCTION/Nico_stts_featurized_all_anions_no_sigmas.csv'
    df = pd.read_csv(features_csv_path)
    llsd = df[df['mat_id'] == mat_id]['LLSD'].to_numpy()[0]
    print(f'{llsd = }')
    return llsd

####################################################################################################
class MDRunAnalysis:
    def __init__(self, mat_id, T, find_start_time=True, correct_drift=False, log_field='temperature_K'):
        self.mat_id = mat_id
        print(f'[MDRunAnalysis.__init__] {mat_id = }')
        self.T = T

        self.datadir = MSD_DIR / f'mat_id-{mat_id}' / f'{T}K'

        self.load_log_data(log_field)
        self.load_trajectories()

        if not find_start_time:
            self.start_time = MAX_START_TIME
        else:
            self.start_time = get_start_time(self.log_data)

        if correct_drift:
            drift = self.compute_drift()
            self.li_traj = drift_correction(self.li_traj,drift)
            self.cation_traj = drift_correction(self.cation_traj,drift)
            self.anion_traj = drift_correction(self.anion_traj,drift)

    def load_log_data(self, log_field):
        self.log_data = np.load(self.datadir / f'{log_field}.npy')
    
    def load_trajectories(self):
        self.li_traj = np.load(self.datadir / f'Li_pos.npy')
        self.cation_traj = np.load(self.datadir / f'cation_pos.npy')
        self.anion_traj = np.load(self.datadir / f'anion_pos.npy')
     
    def compute_drift(self):
            n_frames, n_cation, n_anion = len(self.li_traj), len(self.cation_traj[0]), len(self.anion_traj[0])
            anion_cations = np.zeros((n_frames,n_cation+n_anion,3))
            anion_cations[:,:n_anion] = self.anion_traj
            anion_cations[:,n_anion:] = self.cation_traj
            # Calculate drift as the center of mass of cations and anions
            drift = np.average(anion_cations,axis=1) # shape = (nframes, 3)
            return drift

    def diff_coef_HeMo_style(self, spec_dict=HE_MO_MSD_FIT_ARGS, save_msds=True, time_intervals_nb=-1, load_msds=False, skip_components_fit=False):
        istart = time2frame_index(self.start_time)


        li_traj_eq = self.li_traj[istart:]
        cation_traj_eq = self.cation_traj[istart:]
        anion_traj_eq = self.anion_traj[istart:]

        lili_nn_dist = get_llsd(self.mat_id)

        if time_intervals_nb == -1:
            time_intervals_nb = li_traj_eq.shape[0] - 1
        
        save_dir = self.datadir / f'HeMo_style_{time_intervals_nb}_intervals'
        Path.mkdir(save_dir, exist_ok=True, parents=True)

        li_msd_npy = save_dir / 'Li_MSD.npy' 
        cation_msd_npy = save_dir / 'cation_MSD.npy' 
        anion_msd_npy = save_dir / 'anion_MSD.npy' 

        msds = None
        if load_msds:
            msds = []
            try:
                for npy in [li_msd_npy, cation_msd_npy, anion_msd_npy]:
                    msds.append(np.load(npy))
            except FileNotFoundError as e:
                print(e)
                print('Setting `msds` to None and recomputing all MSDs.')
                msds = None

        diffusivity_analyzer = DiffusivityAnalyzerNico(li_traj_eq, cation_traj_eq, anion_traj_eq, lili_nn_dist, 
                                                       spec_dict=spec_dict, time_intervals_number=time_intervals_nb,
                                                       skip_components_fit=skip_components_fit, msds=msds)
        li_msd = diffusivity_analyzer.li_msd
        cation_msd = diffusivity_analyzer.cation_msd
        anion_msd = diffusivity_analyzer.anion_msd

        if save_msds: 
            np.save(li_msd_npy, li_msd)
            np.save(cation_msd_npy, cation_msd)
            np.save(anion_msd_npy, anion_msd)

        return diffusivity_analyzer.get_summary_dict() | {'eq_start_time': self.start_time}
