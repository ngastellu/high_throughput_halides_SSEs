# coding: utf-8
# Modified version of the code found at: https://github.com/mogroupumd/aimd/blob/master/aimd/diffusion.py 
# Written by Xingfeng He (part of Yifei Mo's research group)
# Distributed under the terms of the MIT License.

from __future__ import division, unicode_literals
from time import perf_counter
from pathlib import Path
import numpy as np
from scipy import stats
from universal_structure_opener import structure_opener
from pymatgen.core.periodic_table import Specie

DT_TRAJ = 200 # 200fs/frame = traj_period * time_step = 100steps/frame * 2fs/step
STRUC_DIR = Path('/gpfs/groups/gc098/yy1098/Structures_ranked_ML/')
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals

class DiffusivityAnalyzerNico:
    def __init__(self, li_traj, cation_traj, anion_traj, lili_nn_dist,
                 time_step=DT_TRAJ, step_skip=1, time_intervals_number=1000,
                 spec_dict=None, msds=None, skip_components_fit=False):
        """
        Calculate MSD from pre-processed data, and implemented linear fitting to obtain diffusivity.

        :param structure (Structure): initial structure
        :param displacements (np.array): numpy array, shape is [n_ions, n_steps, axis]
        :param specie (str): species string, can be Li or Li+, make sure structure has oxidation
                state accordingly.
        :param temperature (float): temperature of MD
        :param time_step (float): time step in MD
        :param step_skip (int): Sampling frequency of the displacements (
                time_step is multiplied by this number to get the real time
                between measurements)
        :param time_intervals_number (int): number of time intervals. Default is 1000
                means there are ~1000 time intervals.
        :param spec_dict (dict): spec dict of linear fitting. Default is
                {'lower_bound': 4.5, 'upper_bound': 0.5, 'minimum_msd_diff': 4.5}
                lower_bound is in unit of Angstrom square
                upper_bound is in unit of total time. 0.5 means upper fitting bound is 0.5*t_total
                minimum_msd_diff is in unit of Angstrom square. msd[upper_bound] - msd[lower_bound] should larger
                than minimum_msd_diff to do linear fitting.
        """
        spec_dict = spec_dict if spec_dict is not None else {'lower_bound_factor': 4.5, 'upper_bound_factor': 0.5,
                                                             'minimum_msd_diff': 4.5}
        if not {'lower_bound_factor', 'upper_bound_factor', 'minimum_msd_diff'} <= set(spec_dict.keys()):
            raise Exception("spec_dict does not have enough parameters.")
        time_step_displacements = time_step * step_skip

        li_traj = li_traj.swapaxes(0,1)
        cation_traj = cation_traj.swapaxes(0,1)
        anion_traj = anion_traj.swapaxes(0,1)
        
        framework_disp = np.concatenate((cation_traj, anion_traj), axis=0)
        drift = np.average(framework_disp, axis=0)[None, :, :] # shape = (1, nframes, 3)
        displacements_final_diffusion_ions = li_traj - drift
        n_ions, n_steps, dim = displacements_final_diffusion_ions.shape

        # time intervals, dt
        dt_indices = np.arange(1, n_steps, max(int((n_steps - 1) / time_intervals_number), 1))
        print(f'{dt_indices = }')
        dt = dt_indices * time_step_displacements

        # calculate msd
        # define functions, algorithm from
        # http://stackoverflow.com/questions/34222272/computing-mean-square-displacement-using-python-and-fft
        def autocorrelation_fft(x):
            N = x.shape[0]
            F = np.fft.fft(x, n=2 * N)
            PSD = F * F.conjugate()
            res = np.fft.ifft(PSD)
            res = (res[:N]).real
            n = N * np.ones(N) - np.arange(N)
            return res / n

        def one_ion_msd_fft(r, dt_indices):
            """
            r (np.array, shape is typically [n_step,3], n_step is number of steps, 3 is 3 dimentions)
            """
            # ------------ S1
            n_step, dim = r.shape
            r_square = np.square(r)
            r_square = np.append(r_square, np.zeros((1, dim)), axis=0)  # (n_step+1, 3)
        
            S1_components = np.zeros((dim, n_step))  # (dim, n_step)
            r_square_sum = 2 * np.sum(r_square, axis=0)  # (3)
            for i in range(n_step):
                r_square_sum = r_square_sum - r_square[i - 1, :] - r_square[n_step - i, :]
                S1_components[:, i] = r_square_sum / (n_step - i)
            S1 = np.sum(S1_components, axis=0)

            # ------------ S2
            S2_components = np.array([autocorrelation_fft(r[:, i]) for i in range(r.shape[1])])  # (dim, N)
            S2 = np.sum(S2_components, axis=0)

            # ------------ return ------------
            return (S1 - 2 * S2)[dt_indices], (S1_components - 2 * S2_components)[:, dt_indices]

        def compute_msd(displacements_arr, dt_indices):
            n_ions, _, dim = displacements_arr.shape
            n_dt = len(dt_indices)
            msd_by_ions = np.empty([n_ions, n_dt])  # shape of n_ions * n_dt
            msd_components_by_ions = np.empty([dim, n_ions, n_dt])  # shape of 3 * n_ions * n_dt
            for i in range(n_ions):
                msd_i, msd_component_i = one_ion_msd_fft(displacements_arr[i, :, :], dt_indices)
                msd_by_ions[i] = msd_i
                msd_components_by_ions[:,i,:] = msd_component_i
            msd = np.average(msd_by_ions, axis=0)
            msd_components = np.average(msd_components_by_ions, axis=1)
            print(f'{msd.shape = }')

            return msd, msd_components

        def get_fit_bounds(msd, lili_nn_dist, spec_dict):
            # one headache, how about error in different axis
            ballistic_cutoff_square_distance = lili_nn_dist * lili_nn_dist * spec_dict['lower_bound_factor']
            ballistic_mask = msd < ballistic_cutoff_square_distance
            if np.all(ballistic_mask):
                print(f'{ballistic_cutoff_square_distance = } > {np.max(msd) = }')
                lower_bound_index = msd.shape[0] - 1
                print(f'Setting {lower_bound_index = }')
            else:
                lower_bound_index = len(msd[msd < ballistic_cutoff_square_distance])
            upper_bound_index = int(len(msd) * spec_dict['upper_bound_factor']) - 1
            print(f'{len(msd) = }')
            print(f'{lower_bound_index = }')
            print(f'{upper_bound_index = }')
            return lower_bound_index, upper_bound_index
        
        # further things, 1. determine lower_index, upper_index 2. linear fitting, 3. error bar
        def fit_msd(msd, msd_components, lower_bound_index, upper_bound_index, skip_components=False):
            """
            if lower_bound_index >= upper_bound_index - 2:
                raise Exception("Maximum MSD is {:.2f}. ".format(max(msd)) + \
                                "MSD array has shape of {}. ".format(msd.shape) + \
                                "Lower bound index is {}, upper bound index is {}. ".format(lower_bound_index,
                                                                                            upper_bound_index) + \
                                "There is no enough data to fit. " + \
                                "Please consider extending your MD simulation or increasing the temperature.")

            if msd[upper_bound_index] - msd[lower_bound_index] < spec_dict['minimum_msd_diff']:
                raise Exception(
                    "Maximum MSD is {:.2f}. ".format(max(msd)) + \
                    "MSD at lower bound is {:.2f}, MSD at upper bound is {:.2f}. The MSD fitting range is too small. " \
                    .format(msd[lower_bound_index], msd[upper_bound_index]) + \
                    "Please consider extending your MD simulation or increasing the temperature.")
            """
            msd_diff = msd[upper_bound_index] - msd[lower_bound_index]
            if lower_bound_index >= upper_bound_index - 2 or \
                                    msd_diff < spec_dict['minimum_msd_diff']:
                slope = -1
                r2 = 0
                if not skip_components:
                    slope_components = np.zeros(dim)
                    r2_components = np.zeros(dim)
                print(f'*** Not fitting MSD! *** {msd_diff = }  ; {lower_bound_index = } ; {upper_bound_index}')
            else:
                slope, _, r, _, _ = stats.linregress(dt[lower_bound_index:upper_bound_index + 1],
                                                            msd[lower_bound_index:upper_bound_index + 1])
                r2 = r*r
                if not skip_components:
                    slope_components = np.zeros(dim)
                    r2_components = np.zeros(dim)
                    for i in range(dim):
                        s_i, _, r_i, _, _ = stats.linregress(dt[lower_bound_index:upper_bound_index + 1],
                                                        msd_components[i, :][lower_bound_index:upper_bound_index + 1]) 
                        slope_components[i] = s_i
                        r2_components[i] = r_i*r_i 
            if not skip_components:
                return slope, r2, slope_components, r2_components
            else:
                return slope, r2, np.ones(3)*-1, np.ones(3)*-1

        if msds is None:
            print(f'Computing MSDs...', flush=True)
            msd_start = perf_counter()
            li_msd, li_msd_components = compute_msd(li_traj, dt_indices)
            cation_msd, cation_msd_components = compute_msd(cation_traj, dt_indices)
            anion_msd, anion_msd_components = compute_msd(anion_traj, dt_indices)
            msd_end = perf_counter()
            print(f'Done with MSDs! [{msd_end - msd_start} seconds]', flush=True)
        else:
            if len(msds) == 6:
                li_msd, cation_msd, anion_msd, li_msd_components, cation_msd_components, anion_msd_components = msds
            elif len(msds) == 3:
                li_msd, cation_msd, anion_msd = msds
                print('[DiffusivityAnalyzerNico.__init__] Only 3 MSDs passed as `msds` arg. Setting `*_msd_components` to 0.')
                if not skip_components_fit:
                    print('!!! CAUTION: `skip_components_fit` is set to `False`. Setting components MSDs to 0 will cause problems. !!!')
                li_msd_components, cation_msd_components, anion_msd_components = np.zeros((3,1))
            else:
                raise ValueError(f"Unexpected length of msds argument: {len(msds) = }. Should be 3 or 6.")

        print('Getting fit bounds...', end=' ', flush=True)
        bounds_start = perf_counter()
        li_lbi, li_ubi = get_fit_bounds(li_msd, lili_nn_dist, spec_dict)
        bounds_end = perf_counter()
        print(f'Done! [{bounds_end - bounds_start} seconds]', flush=True)
        # cation_ubi, cation_lbi = get_fit_bounds(cation_msd, spec_dict)
        # anion_ubi, anion_lbi = get_fit_bounds(anion_msd, spec_dict)

        print(f'Fitting MSD...',end = ' ', flush=True)
        fit_start = perf_counter()
        li_slope, li_r2, li_slope_components, li_r2_components = fit_msd(li_msd, li_msd_components, li_lbi, li_ubi, skip_components=skip_components_fit)
        fit_end = perf_counter()
        print(f'Done! [{fit_end - fit_start} seconds]')
    
        self.drift = drift
        self.drift_maximum = np.max(np.abs(drift), axis=1)[0] # the maximum drift vector of the framework ions, shape is (3,)
        self.displacements_final_diffusion_ions = displacements_final_diffusion_ions
        self.time_step = time_step
        self.step_skip = step_skip
        self.time_step_displacements = time_step_displacements
        self.time_intervals_number = time_intervals_number
        self.spec_dict = spec_dict

        self.dt = dt

        self.li_lower_bound_index = li_lbi
        self.li_upper_bound_index = li_ubi
        # self.cation_lower_bound_index = cation_lbi
        # self.cation_upper_bound_index = cation_ubi
        # self.anion_lower_bound_index = anion_lbi
        # self.anion_upper_bound_index = anion_ubi

        self.li_msd = li_msd
        self.li_msd_components = li_msd_components
        self.cation_msd = cation_msd
        self.cation_msd_components = cation_msd_components
        self.anion_msd = anion_msd
        self.anion_msd_components = anion_msd_components

        self.diffusivity = li_slope / (2 * time_step_displacements * dim) # in (units of li_traj)^2/(units of dt); usually angstrom^2/fs
        self.r2 = li_r2

        self.diffusivity_components = li_slope_components / (2 * step_skip * dim)
        self.r2_components = li_r2_components

    def get_summary_dict(self):
        """
        A summary of information
        :param oxidized_specie (str): specie string with oxidation state. If provided or specie in initial
            function is oxidized, it will calculate conductivity based on nernst-einstein relationship.
        :return: dict of diffusion information
            keys: D, D_components, specie, step_skip, temperature, msd, msd_component, dt, time_intervals_number
                  spec_dict
        """
        d = {"diffusivity": self.diffusivity,
             "diffusivity_components": self.diffusivity_components,
             "r2": self.r2,
             "r2_components": self.r2_components,
             "lower_bound_index": self.li_lower_bound_index,
             "upper_bound_index": self.li_upper_bound_index,
             "step_skip": self.step_skip,
             "dt": self.dt,
             "time_intervals_number": self.time_intervals_number,
             "spec_dict": self.spec_dict,
             "drift_maximum": self.drift_maximum,
              }
        return d


def get_conversion_factor(mat_id, T, specie='Li+'):
    """
    Conversion factor to convert between cm^2/s diffusivity measurements and
    mS/cm conductivity measurements based on number of atoms of diffusing
    species.
    :param structure (Structure): Input structure.
    :param specie (string/specie): Diffusing species string, must contain oxidation state.
    :param temperature (float): Temperature of the diffusion run in Kelvin.
    :return: Conversion factor.
        Conductivity (in mS/cm) = Conversion Factor * Diffusivity (in cm^2/s)
    """
    if type(specie) is Specie:
        df_sp = specie
    else:
        try:
            df_sp = Specie.from_string(specie)
        except:
            raise Exception("Please provide oxidation decorated specie, like Li+, O2-")
    z = df_sp.oxi_state

    structure = structure_opener(filename=str(STRUC_DIR / f'MACE-OMAT_{mat_id}-structure-relaxed.txt.gz'),
    oxidation_dict=oxidation_dict, compressed=True)[0]

    el, occu = structure.composition.items()[0]
    if isinstance(el, Specie):  # oxidation decorated structure
        n = structure.composition[specie]
    else:
        n = structure.composition[str(df_sp.element)]
    if n == 0:
        raise Exception("No specie {} in the structure composition: {}".format(specie, structure.composition))
    vol = structure.volume * 1e-24  # units cm^3
    N_A = 6.022140857e+23
    e = 1.6021766208e-19
    R = 8.3144598
    return 1000 * n / (vol * N_A) * z ** 2 * (N_A * e) ** 2 \
           / (R * T)