#!/usr/bin/env python3

"""Helpers of the MLIP benchmark: readers of the DFT and MLIP results (energies, structures, bandgaps, timings) and parity plots."""

import json
from pathlib import Path
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from universal_structure_opener import universal_structure_opener
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.outputs import Outcar, BSVasprun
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

OUTCAR_SUFFIXES = ['relax1', 'relax2', 'relax3', 'relax4', 'SP']


def get_DFT_energies(model_relax, scaled=True, outcar_suffix='SP'):
    """Reads energies obtained from DFT SP calculation on structures relaxed using `model_relax`."""

    save_dir = BENCHMARK_DIR / 'DFT_reference_energies'


    if model_relax == 'VASP_PBE':
        dft_dir = DFT_DIR / 'VASP-2RELAXp_2RELAXm_1SP' #Here positive and negative point out to the sign of EDIFFG
        outcar_name = f'OUTCAR.{outcar_suffix}'
        save_file = save_dir / f'from_{model_relax}_{outcar_suffix}.json'
    else:
        dft_dir = BENCHMARK_DIR / 'DFT_SP_benchmarks' / f'{model_relax}-{OPTIMIZER}-fmax{FMAX}-maxsteps{MAXSTEPS}'

        if not scaled:
            dft_dir = dft_dir / 'DFT_SP_on_unscaled_starting_structures'
            save_dir = save_dir / 'DFT_SP_on_unscaled_starting_structures'
        outcar_name = 'OUTCAR'
        save_file = save_dir / f'from_{model_relax}-{OPTIMIZER}-fmax{FMAX}-maxsteps{MAXSTEPS}.json'

    Path.mkdir(save_dir, exist_ok=True, parents=True)

    if save_file.exists():
        logger.info('[utils_benchmark.get_DFT_energies] Reading DFT energies from:  %s', save_file)
        out_dict = json.load(save_file.open())
    else:
        logger.info('[utils_benchmark.get_DFT_energies] Saving DFT energies to:  %s', save_file)
        out_dict = {}
        for run_dir in dft_dir.glob('mat_id*'):
            stt_id = run_dir.name
            try:
                outcar = Outcar(run_dir / outcar_name)
                energy = outcar.final_energy
                out_dict[stt_id] = energy
            except Exception as e:
                logger.error(f'ERROR processing {stt_id}: {e}')
                continue
        json.dump(out_dict, save_file.open(mode='w'))
    return out_dict


def get_ML_energies(model_relax, ML_lvl_SP, scaled_starting_structures=True, remove_MP_corrections=True, get_SP_times=False):
    """Reads energies obtained by single-pt ran using `ML_lvl_SP` on structures relaxed using `model_relax`."""

    if model_relax == 'VASP_PBE':
        run_dir = BENCHMARK_DIR / f"from_DFT_relaxed_structures_{CPU_OR_GPU}" / f"SP_by_{ML_lvl_SP}_{CPU_OR_GPU}"
    else:
        if scaled_starting_structures == True:
            run_dir = BENCHMARK_DIR / f"from_{model_relax}_{CPU_OR_GPU}" / f"SP_by_{ML_lvl_SP}_{CPU_OR_GPU}"
        else:
            run_dir = BENCHMARK_DIR / f"from_{model_relax}_{CPU_OR_GPU}" / "SP_on_unscaled_starting_structures" / f"SP_by_{ML_lvl_SP}_{CPU_OR_GPU}"
    batch_ids = range(NBATCHES)

    out_dict = {}
    if get_SP_times == True:
        times_dict = {}

    batch_ids = range(NBATCHES)
    for batch_id in batch_ids:
        datfile = run_dir / f"{ML_lvl_SP}-batch_id-{batch_id}-{OPTIMIZER}-fmax{FMAX}-maxsteps{MAXSTEPS}.json"
        try:
            with open(datfile) as fo:
                data = json.load(fo)
            for stt_id, result in data.items():
                if remove_MP_corrections == True and ML_lvl_SP in ['CHGNet', 'CHGNet-MPtrj-PES-2.7M']:
                    try:
                        out_dict[stt_id] = result[f"{ML_lvl_SP}_energy-withoutMPcorr"]
                    except KeyError:
                        logger.warning('MP corrections not removed! Returning raw ML energy.')
                        out_dict[stt_id] = result[f"{ML_lvl_SP}_energy"]
                else:
                    out_dict[stt_id] = result[f"{ML_lvl_SP}_energy"]

                if get_SP_times == True:
                    times_dict[stt_id] = result["SP_time_seconds"]

        except Exception as e:
            logger.warning('%s', e)
            continue
    if get_SP_times:
        return out_dict, times_dict
    else:
        return out_dict

def _get_DFT_structures():
    strucdir = BENCHMARK_DIR / 'Starting_structures/DFT_relaxed_structures'
    with open(strucdir / 'structure_names.txt') as fo:
        stt_ids = [line.strip() for line in fo.readlines()]
    stts = universal_structure_opener(strucdir / 'structures.txt.gz')
    return {stt_id: stt for stt_id, stt in zip(stt_ids, stts)}

def _get_time_from_outcar(outcar):
    try:
        # 6th field of the 11th line from the end of the OUTCAR (read without spawning a shell)
        with open(outcar, 'r') as f:
            tail = deque(f, maxlen=11)
        return float(tail[0].split()[5])
    except Exception as e:
        logger.error(f'[_get_time_from_outcar] !!! ERROR processing {outcar}: {e} !!!')
        return None

def _get_DFT_relax_times(structures_dict):
    """Gets CPU time required to run 2 relax+ and 2 relax- with VASP on the structures contained in `structures_dict`."""
    for stt_id, stt in structures_dict.items():
        rundir = DFT_DIR / 'VASP-2RELAXp_2RELAXm_1SP' / stt_id
        outcars = rundir.glob('OUTCAR.relax*')
        tot_relax_time = 0
        for outcar in outcars:
            outcar_time = _get_time_from_outcar(outcar)
            if outcar_time is not None:
                tot_relax_time += outcar_time
            else:
                logger.info(f'[_get_DFT_relax_times] Assigning None to {stt_id}.')
                tot_relax_time = None
                break
        structures_dict[stt_id] = {'structure': stt, 'relax_time_seconds': tot_relax_time}
    return structures_dict

def get_full_DFT_times():
    out_dict = {}
    datadir = DFT_DIR / 'VASP-2RELAXp_2RELAXm_1SP'

    for stt_dir in datadir.glob('mat_id-[0-9]*-stt-*[0-9]'):
        stt_id = stt_dir.name
        outcars = [stt_dir / f'OUTCAR.{sfx}' for sfx in OUTCAR_SUFFIXES]
        tot_time_DFT = 0
        for outcar in outcars:
            tot_time_DFT += _get_time_from_outcar(outcar)
        out_dict[stt_id] = tot_time_DFT

    return out_dict

def get_DFT_SP_times():
    out_dict = {}
    datadir = DFT_DIR / 'VASP-2RELAXp_2RELAXm_1SP'

    for stt_dir in datadir.glob('mat_id-[0-9]*-stt-*[0-9]'):
        stt_id = stt_dir.name
        out_dict[stt_id] = _get_time_from_outcar(stt_dir / 'OUTCAR.SP')
    return out_dict




def get_relaxed_structures(model_relax, scaled_starting_structures=True, relax_time=False):
    if model_relax == 'VASP_PBE':
        if relax_time == True:
            structures = _get_DFT_structures()
            return _get_DFT_relax_times(structures)
        else:
            return _get_DFT_structures()
    else:
        if scaled_starting_structures:
            strucdir = BENCHMARK_DIR / f'from_{model_relax}_{CPU_OR_GPU}/relax-start_from_unrelaxed_structures-scaled'
        else:
            strucdir = BENCHMARK_DIR / f'from_{model_relax}_{CPU_OR_GPU}/relax-start_from_unrelaxed_structures'
        out_dict = {}
        datfiles = [strucdir / f'{model_relax}-batch_id-{nn}-FIRE-fmax{FMAX}-maxsteps{MAXSTEPS}.json' for nn in range(20)]
        for datfile in datfiles:
            logger.info('%s', datfile)
            try:
                with open(datfile) as fo:
                    data = json.load(fo)
                for stt_id, result in data.items():
                    if relax_time == True:
                        stt = Structure.from_dict(result['structure'])
                        relax_t = result['time_seconds']
                        out_dict[stt_id] = {'structure': stt, 'relax_time_seconds': relax_t}
                    else:
                        out_dict[stt_id] = Structure.from_dict(result['structure'])
            except Exception as e:
                logger.error('!!! ERROR in benchmark_run.get_relaxed_structures !!!')
                logger.warning('%s', e)
        return out_dict


def parity_plot(model_relax, model_SP, scaled=True):

    save_dir = BENCHMARK_DIR / 'parity_plots' / f'{OPTIMIZER}-fmax{FMAX}-maxsteps{MAXSTEPS}'
    Path.mkdir(save_dir, parents=True, exist_ok=True)

    data_DFT = get_DFT_energies(model_relax, scaled=scaled)
    data_ML = get_ML_energies(model_relax, model_SP)

    stt_ids = data_DFT.keys()
    eDFT = [data_DFT[stt_id] for stt_id in stt_ids]
    eML = [data_ML[stt_id] for stt_id in stt_ids]

    fig, ax = plt.subplots()

    ax.plot(eDFT, eML, 'ro', alpha=0.75, ms=1.0, lw=0.7)

    # Plot y = x line
    lims = [min([ax.get_xlim(), ax.get_ylim()]), max([ax.get_xlim(), ax.get_ylim()])]
    yx = np.linspace(lims[0], lims[1], 100)
    ax.plot(yx.T, yx.T, 'k--', alpha=0.75, lw=0.7)

    ax.set_aspect('equal')
    ax.set_xlabel('DFT energies [eV]')
    ax.set_ylabel(f'{model_SP} energies [eV]')
    ax.set_title(f'Structures relaxed with {model_relax}')

    fig.savefig(save_dir / f'relax-{model_relax}_SP-{model_SP}.png', dpi=300)
    plt.close(fig)

def get_natoms(model_relax='VASP_PBE'):
    """Creates dictionary whose keys are stt_ids and values are the nb of atoms in each structure.
    The `model_relax` should have no bearing on the actual result (used for testing)."""

    data_path = BENCHMARK_DIR / 'natoms' / f'{model_relax}.json'
    data_path.parent.mkdir(parents=True, exist_ok=True)

    if data_path.exists():
        try:
            return json.load(data_path.open())
        except Exception as e:
            logger.warning('%s', e)
            logger.warning(f'Removing {str(data_path)} and re-running.')
            data_path.unlink()
            return get_natoms(model_relax)


    else:
        if model_relax == 'VASP_PBE':
            out_dict = _get_natoms_from_DFT()
        else:
            strucdir = BENCHMARK_DIR / f'from_{model_relax}_{CPU_OR_GPU}' / 'relax-start_from_unrelaxed_structures-scaled'
            out_dict = {}
            datfiles = [strucdir / f'{model_relax}-batch_id-{nn}-FIRE-fmax{FMAX}-maxsteps{MAXSTEPS}.json' for nn in range(20)]
            for datfile in datfiles:
                with open(datfile) as fo:
                    data = json.load(fo)
                for stt_id, result in data.items():
                    stt = Structure.from_dict(result['structure'])
                    out_dict[stt_id] = len(stt)

        json.dump(out_dict, data_path.open(mode='w'))

        return out_dict

def _get_natoms_from_DFT():
    structures = _get_DFT_structures()
    return {stt_id:len(stt) for stt_id, stt in structures.items()}

def read_DFT_bandgap(rundir, efermi=None):
    outfile = rundir / 'vasprun.HSE.xml'
    kpts_file = rundir / 'KPOINTS.HSE'
    vasprun = BSVasprun(outfile, parse_projected_eigen=False)
    return vasprun.get_band_structure(kpoints_filename=kpts_file, efermi=efermi, line_mode=False).get_band_gap()['energy']

def get_DFT_bandgaps():
    BS_rundir = DFT_DIR / 'HSE_Bandgap_calculations/VASP-random-HSE_BG'
    stt_ids = [d.name for d in BS_rundir.glob('mat_id*')]
    out_dict = {}
    nerr = 0
    for stt_id in stt_ids:
        try:
            out_dict[stt_id] = read_DFT_bandgap(BS_rundir / stt_id)
        except Exception as e:
            logger.error('%s %s', f'ERROR reading DFT bandgap for {stt_id}: ', e)
            nerr += 1
            continue
    logger.error(f'{nerr} / {len(stt_ids)} errors.')
    return out_dict

def get_MEGNet_bandgaps(model_relax):
    folder = 'from_DFT_relaxed_structures' if model_relax == 'VASP_PBE' else f'from_{model_relax}'
    datfile = BENCHMARK_DIR / f'{folder}_{CPU_OR_GPU}' / f'MEGNet_bandgaps_{OPTIMIZER}_fmax{FMAX}_maxsteps{MAXSTEPS}_{CPU_OR_GPU}.json'
    return json.load(datfile.open('r'))

def get_DFT_bandgap_times(stt_ids):
    """Gets CPU time required to run 2 relax+ and 2 relax- with VASP on the structures contained in `structures_dict`."""
    out_dict = {}
    for k, stt_id in enumerate(stt_ids):
        logger.info('%s', k)
        rundir = DFT_DIR / 'HSE_Bandgap_calculations' / 'VASP-random-HSE_BG' / stt_id
        try:
            outcars = rundir.glob('OUTCAR.*')
            tot_relax_time = 0
            for outcar in outcars:
                tot_relax_time += _get_time_from_outcar(outcar)
        except Exception as e:
            logger.error('%s %s', f'ERROR with {stt_id}: ', e)
            continue
        out_dict[stt_id] = tot_relax_time
    return out_dict

def final_relax_energies(model_relax, scaled=True, remove_MP_corrections=True, outcar_suffix='relax4'):
    out_dict = {}
    if model_relax == 'VASP_PBE':
        out_dict = get_DFT_energies(model_relax, scaled=scaled, outcar_suffix=outcar_suffix)
    else:
        if scaled == True:
            datadir = BENCHMARK_DIR / f'from_{model_relax}_{CPU_OR_GPU}/relax-start_from_unrelaxed_structures-scaled/'
        else:
            datadir = BENCHMARK_DIR / f'from_{model_relax}_{CPU_OR_GPU}/relax-start_from_unrelaxed_structures/'
        datfiles = [datadir / f'{model_relax}-batch_id-{nn}-FIRE-fmax{FMAX}-maxsteps{MAXSTEPS}.json' for nn in range(20)]
        for datfile in datfiles:
            data = json.load(datfile.open())
            for stt_id, result in data.items():
                if remove_MP_corrections == True and model_relax in ['CHGNet', 'CHGNet-MPtrj-PES-2.7M']:
                    try:
                        out_dict[stt_id] = result[f"{model_relax}_energy-withoutMPcorr"]
                    except KeyError:
                        logger.warning('MP corrections not removed! Returning raw ML energy.')
                        out_dict[stt_id] = result[f"{model_relax}_energy"]
                else:
                    try:
                        out_dict[stt_id] = result[f"{model_relax}_energy"]
                    except Exception:
                        logger.error(f'[utils_benchmark.final_relax_energies] Error getting relax energy for {stt_id}.')
                        continue
    return out_dict




