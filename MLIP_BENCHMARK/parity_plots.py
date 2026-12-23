#!/usr/bin/env python3

"""Draw the parity plots (ML versus DFT energies) of the benchmark."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from benchmark_run import BenchmarkRun
from logging_utils import get_logger
logger = get_logger(__file__)

# Global vars
DFT_DIR = Path('Test/DFT/')
BENCHMARK_DIR = Path('Test/ML_BENCHMARK/')
OPTIMIZER = 'FIRE'
FMAX = 0.05
MAXSTEPS = 1000
CPU_OR_GPU = 'CPU'
NBATCHES = 20
MODEL_LIST = ['VASP_PBE',
            'CHGNet',
            'CHGNet-MPtrj-PES-2.7M',
            'DeepMD-mptrj',
            'DeepMD-openlam',
            'M3GNet-PES',
            'MACE-MP',
            'MACE-OMAT',
            'MatterSim']


def parity_plot(model_relax, model_SP):

    save_dir = BENCHMARK_DIR / 'parity_plots' / f'{OPTIMIZER}-fmax{FMAX}-maxsteps{MAXSTEPS}_without_MPcorr'
    Path.mkdir(save_dir, parents=True, exist_ok=True)

    benchmark_run = BenchmarkRun(model_relax, model_SP, remove_MP_corrections=True)


    data_DFT = benchmark_run.get_DFT_energies()
    data_ML = benchmark_run.ML_energies

    mat_ids = data_DFT.keys()
    eDFT = [data_DFT[mat_id] for mat_id in mat_ids]
    eML = [data_ML[mat_id] for mat_id in mat_ids]

    fig, ax = plt.subplots()

    ax.plot(eDFT, eML, 'ro', alpha=0.75, ms=1.0, lw=0.7)

    # Plot y = x line
    lims = [min([ax.get_xlim(), ax.get_ylim()]), max([ax.get_xlim(), ax.get_ylim()])]
    yx = np.linspace(lims[0], lims[1], 100)
    ax.plot(yx.T, yx.T, c='k', ls='--', alpha=0.75, lw=0.7)

    ax.set_aspect('equal')
    ax.set_xlabel('DFT energies [eV]')
    ax.set_ylabel(f'{model_SP} energies [eV]')
    ax.set_title(f'Structures relaxed with {model_relax}')

    fig.savefig(save_dir / f'relax-{model_relax}_SP-{model_SP}.png', dpi=300)
    plt.close(fig)



for model_relax in MODEL_LIST:
    logger.info(f'\nParity plots for {model_relax} structures: ')
    for model_SP in MODEL_LIST:
        if model_SP == 'VASP_PBE':
            continue
        logger.info('%s', model_SP)
        parity_plot(model_relax, model_SP)




