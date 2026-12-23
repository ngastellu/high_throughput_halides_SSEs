"""BenchmarkRun: energies, structures, bandgaps and timings of one (relaxation MLIP, single-point MLIP) pair of the benchmark, with MAE against the DFT reference."""

from utils_benchmark import (
    final_relax_energies,
    get_DFT_bandgaps,
    get_DFT_energies,
    get_DFT_SP_times,
    get_MEGNet_bandgaps,
    get_ML_energies,
    get_natoms,
    get_relaxed_structures,
    parity_plot,
)
from logging_utils import get_logger
logger = get_logger(__file__)

class BenchmarkRun:
    def __init__(self, model_relax, model_SP,
                 scaled_starting_structures=True,
                 load_structures=False,
                 remove_MP_corrections=True,
                 relax_time=False,
                 SP_time=False,
                 outcar_suffix='SP'):

        self.model_relax = model_relax
        self.model_SP = model_SP
        self.scaled_starting_structures = scaled_starting_structures
        self.remove_MP_corrections = remove_MP_corrections
        self.outcar_suffix = outcar_suffix

        self.structures = None
        self.natoms = None

        if model_SP == 'VASP_PBE':
            self.ML_energies = None
            self.DFT_energies = self.get_DFT_energies()
            self.stt_ids = set(self.DFT_energies.keys())
            if SP_time == True:
                self.SP_times = get_DFT_SP_times()

        else:
            if SP_time == True:
                self.ML_energies, self.SP_times = get_ML_energies(model_relax, model_SP, scaled_starting_structures=scaled_starting_structures, remove_MP_corrections=remove_MP_corrections, get_SP_times=True)
            else:
                self.ML_energies = get_ML_energies(model_relax, model_SP, scaled_starting_structures=scaled_starting_structures, remove_MP_corrections=remove_MP_corrections)
            self.DFT_energies = None
            self.stt_ids = set(self.ML_energies.keys())

        if load_structures == True:
            structures_dict = get_relaxed_structures(model_relax, scaled_starting_structures=scaled_starting_structures, relax_time=relax_time)
            if relax_time == True:
                self.structures = {stt_id:structures_dict[stt_id]['structure'] for stt_id in structures_dict.keys()}
                self.relax_times = {stt_id:structures_dict[stt_id]['relax_time_seconds'] for stt_id in structures_dict.keys()}
            else:
                self.structures = structures_dict
            self.natoms = {}
            logger.info('# of structures =  %s', len(self.structures))
            for stt_id in self.structures.keys():
                try:
                    self.natoms[stt_id] = len(self.structures[stt_id])
                except (KeyError, TypeError):
                    logger.error(f'ERROR with {stt_id}')
                    logger.warning('%s', len(self.structures))

    def get_DFT_energies(self):
        self.DFT_energies = get_DFT_energies(self.model_relax, scaled=self.scaled_starting_structures, outcar_suffix=self.outcar_suffix)
        return self.DFT_energies

    def compute_MAE(self, full_DFT_ref=True, energy_type='SP'):
        if full_DFT_ref == True:
            if energy_type == 'relax' and self.outcar_suffix != 'relax4':
                logger.warning(f"""!!! WARNING [BenchmarkRun.compute_MAE] !!! 
                      Comparing DFT energies from "OUTCAR.{self.outcar_suffix} to ML energies from last relaxation step. Logical choice of `outcar_suffix` arg is relax4 ...
                      """)
            reference_energies = get_DFT_energies('VASP_PBE', outcar_suffix=self.outcar_suffix) # DFT energies obtained on DFT-relaxed structures
        else:
            if self.DFT_energies is not None:
                reference_energies = self.DFT_energies
            else:
                self.DFT_energies = self.get_DFT_energies()
                reference_energies = self.DFT_energies

        if energy_type == 'relax':
            check_energies = self.get_relax_final_energies()
        else:
            if self.model_SP == 'VASP_PBE':
                check_energies = self.DFT_energies # DFT energies obtained on ML- or DFT-relaxed structures (depending on model_relax)
            else:
                check_energies = self.ML_energies
        if self.natoms is None:
            self.natoms = get_natoms()

        MAE = 0
        #for stt_id, eref in reference_energies.items():
        N = 0
        for stt_id, echeck in check_energies.items():
            try:
                eref = reference_energies[stt_id]
                MAE += abs(echeck - eref) / self.natoms[stt_id]
                N += 1
            except Exception as e:
                logger.error(f'[BenchmarkRun.compute_MAE] ERROR with {stt_id}: {e}')
                continue
        logger.info(f'{N}/{len(check_energies)} success')
        MAE /= N
        return MAE

    def make_parity_plot(self):
        parity_plot(self.model_relax, self.model_SP)

    def average_compute_time(self):
        result = 0
        stt_ids_relax = set(self.relax_times.keys())
        stt_ids_SP = set(self.SP_times.keys())
        common_ids = stt_ids_relax & stt_ids_SP
        nsuccessful = 0
        for stt_id in common_ids:
            relax_time = self.relax_times[stt_id]
            SP_time = self.SP_times[stt_id]
            if relax_time is not None and SP_time is not None:
                result += (relax_time + SP_time)
                nsuccessful += 1
        return result / nsuccessful

    def get_relax_final_energies(self):
        return final_relax_energies(self.model_relax, scaled=self.scaled_starting_structures, remove_MP_corrections=self.remove_MP_corrections, outcar_suffix=self.outcar_suffix)

class BenchmarkRun_BS:
    def __init__(self, model_relax, DFT_bandgaps=None):
        if DFT_bandgaps is None:
            self.DFT_bandgaps = get_DFT_bandgaps()
        else:
            self.DFT_bandgaps = DFT_bandgaps
        self.ML_bandgaps = get_MEGNet_bandgaps(model_relax)
        self.stt_ids = list(self.DFT_bandgaps.keys())

    def compute_MAE(self):
        MAE = 0
        for stt_id in self.stt_ids:
            MAE += abs(self.DFT_bandgaps[stt_id] - self.ML_bandgaps[stt_id])
        N = len(self.stt_ids)
        return MAE / N




