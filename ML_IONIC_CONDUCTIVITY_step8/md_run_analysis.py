import os
from pathlib import Path
from monty.serialization import dumpfn, loadfn
import numpy as np
import pandas as pd
from scipy.linalg import lstsq

from diffusivity_analyzer import DiffusivityAnalyzerNico

"""The MDRunAnalysis class packages all of the MD data necessary
to estimate the ionic conductivity from a single MD simulation.

ALL TIMES IN THIS FILE ARE IN fs."""

####################################################################################################
# Global constants 
####################################################################################################
# Directories
MAIN_DIR = Path('/gpfs/groups/gc098/yy1098/ML_IONIC_CONDUCTIVITY_step8')
MD_DIR = MAIN_DIR / 'M3GNet-PES_633-Berendsen-Langevin-500k_steps'
MSD_DIR = MAIN_DIR / 'MD_ANALYSIS'
#################################################################
# MD params
DT_LOG = 20 # 20fs/line = log_period * time_step = 10steps/line * 2fs/step
DT_TRAJ = 200 # 200fs/frame = traj_period * time_step = 100steps/frame * 2fs/step
R2_ROUNDING = 4 # rounding of the R^2
PATIENCE_FOR_START_TIME = 3 # useful for part 1): patience
DIFF_SCALING = 1.2 # scaling imprecision for energy differences 
DIFF_SCALING_FIT = 2.0
WARNING_MSD_DIFF = 2.5 # useful in part 3): MSD change threshold to consider a run is problematic due to its anions or cations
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
# Diffusion functions
####################################################################################################
def find_fit_start_index(msd):
    """
    Given a MSD curve, returns the index of the beginning of its linear(-ish) regime.
    This function follows the same method as `get_start_time`, with some minor modifications for convenience.
    """
    print(f'{msd.shape = }')
    msd_slope = np.diff(msd) / DT_TRAJ
    iref = -6
    half_window_size = 5
    data = msd_slope[iref-half_window_size:iref+half_window_size]
    print(data)
    fit = np.mean(msd_slope[iref-half_window_size:])
    reference = np.sum(np.abs(data-fit))
    print(f'{reference = }')

    count_ok = []
    istart = 5 
    istart_max = int(msd_slope.shape[0]/ 2) # fall back value in case shit fails
    start_time = istart_max
    print(f'{istart_max = }')
    for i in range(istart, istart_max):
        print(f'--- {i = } ---')
        data = msd_slope[i-half_window_size:i+half_window_size]
        fit = np.mean(msd_slope[i-half_window_size:])
        sum_residuals = np.sum(np.abs(data-fit))
        print(f'{sum_residuals = }')
        if sum_residuals < DIFF_SCALING_FIT * reference:
            print('ye!')
            count_ok.append(i)
        # Else reset patience
        else:
            print('nah')
            count_ok = []
        # If patience is reached, stop the algorithm
        print('-'*20)
        if len(count_ok) == PATIENCE_FOR_START_TIME:
            start_time = count_ok[0] # maybe add + half_window_size here?
            print(f'Done! {count_ok = } ---> {start_time = }')
            break
    # Save the start_time
    istart = min((istart_max, start_time)) # NICO: we must fit at least half of the resampled MSD curve
    return istart


    
def _divisors(Nframes):
    """Returns list of divisors of `Nframes`, excluding 1, and `Nframes`."""
    divisors = []
    for i in range(2, int(np.sqrt(Nframes))+1):
        if Nframes % i == 0:
            divisors.append(i)
            if Nframes // i != i:
                divisors.append(Nframes//i)
    return np.array(divisors)

def _msd(traj_eq):
    # traj_eq has shape (nframes, natoms, 3)
    Natoms = traj_eq.shape[1]
    return np.sum(np.sum((traj_eq - traj_eq[0])**2,axis=1),axis=1)/Natoms

def mean_square_displacement(traj, i_start=0, i_end=None, nsplits=1):
    """
    Computes MSD of a trajectory. If `nsplits` > 1, we first divide the trajectory into `nsplits` 
    sub-trajectories, compute their MSD, and return the average MSD of the sub-trajectories.
    
    IMPORTANT: `nsplits` must be a divisor of the number of frames in traj[i_start:i_end].
    """
    # Keep only part of trajectory that is at eqbm
    if i_end is None:
        traj_eq = traj[i_start:]
    else:
        traj_eq = traj[i_start:i_end]

    if nsplits == 1:
        return _msd(traj_eq)
    else:
        subtrajs = np.split(traj_eq, nsplits)
        return np.vstack([_msd(subtraj) for subtraj in subtrajs]) 
        

def diff_coef_li(li_msd):
        lstsq_result = lstsq(
                                np.vstack([[DT_LOG*i for i in range(len(li_msd))], np.ones(len(li_msd))]).T,
                                li_msd)[:2]
        slope,r2 = lstsq_result[0][0], 1-lstsq_result[1]/(len(li_msd) * li_msd.var())
        D = slope * 1.0e-20 / 1.0e-15 # angstrom^2/fs ---> m^2/s
        return D, r2
####################################################################################################
# Drift functions
####################################################################################################
def drift_correction(traj, drift):
    """Removes the center of mass from each frame of traj.
    `traj` has shape (Nframes, Natoms, 3) and `drift` has (Nframes, 3) (average of all positions for each frame)."""
    return traj - drift[:,None,:] # add axis to drift to allow proper broadcasting between the two arrays
    
def check_drift(msd, drift_tol=WARNING_MSD_DIFF, reference_frame=10):
    if msd.ndim > 1:
        msd = np.mean(msd, axis=0) # creates a copy of msd; does not affect it outside of this function's scope
    delta = msd.max() - msd[reference_frame]
    return delta > drift_tol, delta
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
    def __init__(self, mat_id, T, find_start_time=True, correct_drift=False, log_field='temperature_K', find_fit_start=False):
        self.mat_id = mat_id
        print(f'[MDRunAnalysis.__init__] {mat_id = }')
        self.T = T

        self.datadir = MSD_DIR / f'mat_id-{mat_id}' / f'{T}K'

        self.load_log_data(log_field)
        self.load_trajectories()

        self.find_fit_start = find_fit_start

        if not find_start_time:
            self.start_time = MAX_START_TIME
        else:
            self.start_time = get_start_time(self.log_data)

        if correct_drift:
            drift = self.compute_drift()
            self.li_traj = drift_correction(self.li_traj,drift)
            self.cation_traj = drift_correction(self.cation_traj,drift)
            self.anion_traj = drift_correction(self.anion_traj,drift)
    
    def diff_coef(self, end_time=None, split_subtrajs=True):
        """Workhorse function of this class"""
        # Determine earliest time frame to consider when computing MSD
        # We exclude the early part of trajectory which corresponds to the equilibration and is therefore unphysical.

        self.compute_MSDs(t_end=end_time, split=split_subtrajs)
        self.check_framework_drift()

        if split_subtrajs:
            D_subtrajs = np.zeros(self.li_msd.shape[0])
            r2_subtrajs = np.zeros(self.li_msd.shape[0])

            if self.find_fit_start:
                for k, li_msd in enumerate(self.li_msd):
                    self.fit_start_index = find_fit_start_index(np.mean(self.li_msd, axis=0))
                D_subtrajs[k], r2_subtrajs[k] = diff_coef_li(li_msd[self.fit_start_index:])
                D, r2 = diff_coef_li(np.mean(self.li_msd, axis=0)[self.fit_start_index:])
            else:
                for k, li_msd in enumerate(self.li_msd):
                    D_subtrajs[k], r2_subtrajs[k] = diff_coef_li(li_msd[self.fit_start_index])
                D, r2 = diff_coef_li(np.mean(self.li_msd, axis=0))
            return D, r2, D_subtrajs, r2_subtrajs
        else:
            assert self.li_msd.ndim == 1, f'li_msd should be 1D, but instead we have: {self.li_msd.shape = }'
            return diff_coef_li(self.li_msd)
                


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

    def compute_MSDs(self, t_end=None, split=True):
        if split:
            self.nsplits = self.get_nsplits(t_end)
        else:
           self.nsplits = 1
        i_start = time2frame_index(self.start_time)
        if t_end is None:
            i_end = None
        else:
            i_end = time2frame_index(t_end)
        
        self.li_msd = mean_square_displacement(self.li_traj, i_start, i_end, self.nsplits)
        self.cation_msd = mean_square_displacement(self.cation_traj, i_start, i_end, self.nsplits)
        self.anion_msd = mean_square_displacement(self.anion_traj, i_start, i_end, self.nsplits)

    
    def check_framework_drift(self):
        self.warnings = []
        for msd, ion_type in zip([self.cation_msd, self.anion_msd],['cation', 'anion']):
            drift_bool, delta = check_drift(msd)
            if drift_bool:
                self.warnings.append(f'Big {ion_type} drift: {delta}')

    def get_nsplits(self, t_end=None,dt_lo=10000, dt_hi=50000):
        """
        Determines the number of sub-trajectories over which to average the MSD, based on the number of frames
        in the full equilibrated trajectory (determined by `t_start` and `t_end`).
        Operates under the following constraints: 
            - the sub-trajectories must of a duration greater than `dt_lo` and smaller than `dt_hi`
            - the number of sub-trajectories must be a divisor of the total number of frames in the equilibrated
            trajectory (all subtrajectories must have the same nb of frames in order to average their MSDs properly)
        If either condition is not met, we remove one frame from the equlibrated trajectory until they both are.
        """
        if t_end is None:
            t_end = DT_TRAJ * (len(self.li_traj)-1) # remove 1 to neglect initial frame
        nframes_eq = time2frame_index(t_end - self.start_time) + 1
        n_lo = time2frame_index(dt_lo)
        n_hi = time2frame_index(dt_hi)
        divisors = _divisors(nframes_eq)
        mask = ((nframes_eq / divisors) >= n_lo) * ((nframes_eq / divisors) <= n_hi)
        while mask.sum() == 0:
            nframes_eq -= 1
            divisors = _divisors(nframes_eq)
            mask = ((nframes_eq / divisors) >= n_lo) * ((nframes_eq / divisors) <= n_hi)

        nsplits = divisors[mask].min()
        # Recompute t_start in case we have had to remove frames to get proper divisors
        self.start_time = t_end - (nframes_eq-1) * DT_TRAJ 
        self.dt_subtraj = (t_end - self.start_time) / nsplits
        assert self.dt_subtraj >= dt_lo and self.dt_subtraj <= dt_hi
        return nsplits 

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