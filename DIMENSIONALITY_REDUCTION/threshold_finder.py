from pathlib import Path
import numpy as np
import pandas as pd


def threshold_from_superionic_fraction(sigmas, superionic_fraction):
    """Determines what conductivity value to chose as the 'superionic' threshold for the fraction of structures deemed superionic to be   
    `superionic_fraction`."""
    
    N_stt = sigmas.shape[0]
    isorted = np.argsort(sigmas)[::-1] #sort in descending order so that
    icutoff = int(N_stt*superionic_fraction)
    return sigmas[icutoff]
    


sigmas_csv = Path('~/Desktop/simulation_outputs/halides/ML_IONIC_CONDUCTIVITY_step8/sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv')
sigmas = pd.read_csv(sigmas_csv)['sigma_Li[mS/cm]'].to_numpy()

superionic_fraction = float(input('Fraction of superionic structures: '))
print('Cutoff sigma for the above fraction of structures to be classified as superionic = ', threshold_from_superionic_fraction(sigmas, superionic_fraction))