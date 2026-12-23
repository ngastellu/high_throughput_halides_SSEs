"""Plot the mean-squared displacements of the Li, cation and anion sublattices with the fit window of the He-Mo analysis."""

from pathlib import Path
from time import perf_counter
from monty.serialization import loadfn
import numpy as np
import matplotlib.pyplot as plt
from md_run_analysis import MAIN_DIR
from md_run_status_check import get_candidate_ids
from logging_utils import get_logger
logger = get_logger(__file__)

MSD_DIR = MAIN_DIR / 'MD_ANALYSIS'
FIGURES_DIR = MAIN_DIR / 'MSD_plots'

def plot_MSDs(mat_id, T ,li_msd, cation_msd, anion_msd, dt, lbi, ubi):

    savedir = FIGURES_DIR / f'mat_id-{mat_id}' / 'HeMo_style'
    Path.mkdir(savedir, exist_ok=True, parents=True)
    MSDs = [li_msd, cation_msd, anion_msd]
    labels = ['Li', 'cations', 'anions']
    colours = ['#FE693E','#3EFE69','#693efe']

    fig, ax = plt.subplots()

    dt /= 1000.0 # convert from fs to ps

    for msd, lbl, clr in zip(MSDs, labels, colours):
        ax.plot(dt, msd, c=clr, lw=0.8, label=lbl)
    ax.axvline(x=dt[lbi], ymin=0, ymax=1, c='k', ls='--', lw=0.8)
    ax.axvline(x=dt[ubi], ymin=0, ymax=1, c='k', ls='--', lw=0.8)
    ax.legend()
    ax.set_xlabel('Time [ps]')
    ax.set_ylabel(r'MSD [$\mathrm{\AA}^2$]')
    plt.savefig(savedir / f'MSD_{T}K.png', dpi=300, bbox_inches="tight")

mat_ids = get_candidate_ids()
T = 300
time_intervals_nb = -1

if time_intervals_nb == -1:
    dat = loadfn(MAIN_DIR / f'MD_analysis_summary_{T}K_HeMo_max_intervals.json')
else:
    dat = loadfn(MAIN_DIR / f'MD_analysis_summary_{T}K_HeMo_{time_intervals_nb}_intervals.json')

for mat_id in mat_ids:
    logger.info(f'\n----- {mat_id} -----')
    if time_intervals_nb == -1:
        mat_dir = MSD_DIR / f'mat_id-{mat_id}' / f'{T}K'
        HeMo_dirs = sorted(list(mat_dir.glob('HeMo_style_*_intervals')), key=lambda x: int(x.name.split('_')[2]))
        msd_dir = HeMo_dirs[-1]
        logger.info(f'{msd_dir = }')
    else:
        msd_dir = MSD_DIR / f'mat_id-{mat_id}' / f'{T}K' / f'HeMo_style_{time_intervals_nb}_intervals'
    li_msd = np.load(msd_dir / 'Li_MSD.npy')
    cation_msd = np.load(msd_dir / 'cation_MSD.npy')
    anion_msd = np.load(msd_dir / 'anion_MSD.npy')
    mat_dat = dat[f'mat_id-{mat_id}']
    dt = mat_dat['dt'].astype('float')
    lbi = mat_dat['lower_bound_index']
    ubi = mat_dat['upper_bound_index']

    logger.info('Plotting MSDs...')
    plot_start = perf_counter()
    plot_MSDs(mat_id, T, li_msd, cation_msd, anion_msd, dt, lbi, ubi)
    plot_end = perf_counter()
    logger.info(f'Done! {plot_end - plot_start} seconds')




