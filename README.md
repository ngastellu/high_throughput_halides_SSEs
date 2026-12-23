# High-throughput screening of halide solid-state electrolytes — code companion

Python scripts used to screen about 10,100 Li-containing halide and oxyhalide compositions (Li + {Ca, Y, Ti, Zr, Ta, Zn, Al, In, Si, Bi} + {F, Cl, Br, I, O}) as solid-state electrolytes. The pipeline relies on machine-learned interatomic potentials (MLIPs), with DFT calculations used as a reference.

> **Article:** `[Exploring Li3InCl6-derived halide solid electrolytes at scale with machine learning interatomic potentials. 2026. Authors: Nicolas Gastellu, Pablo Roseiro, Sonia Yousfi, Pierre-Luc Carrier, Kirk H. Bevan, Chisu Kim and Yasmine Benabed]`

> **Temporary repository.** This repository is a temporary location, created so that the code accompanying the article can be consulted during the publication process. When the review is complete, it will be moved to a Hydro-Québec Git repository and this address will stop being maintained. The content may change before then. To cite the work, please use the article (see below) rather than the address of this repository.

## Status and support

This repository is a **publication companion with no active maintenance**. It documents the methods of the article and allows the computations to be inspected; it is not a reusable package or a tool. No support, issue handling or contributions are offered. The scripts were written for a specific HPC environment (SLURM, MPI) and will need adaptation before any re-run.

## Contents

- **`common/`**: Shared modules imported by the other folders: a reader/writer for multi-POSCAR `.txt`/`.txt.gz` files, a loader that turns an MLIP name (MACE, CHGNet, MatterSim, DeepMD, matgl) into an ASE calculator, and the shared logging setup.
- **`BLUEPRINTS_step0/`** (stage 0): Lists every blueprint, meaning the allowed charges and fractions of the metals and anions in a 40-ion cell derived from Li3InCl6. For each blueprint it substitutes species in `reference_POSCAR` in every possible way and removes symmetry-equivalent structures. Large blueprints are split into slices, compared and merged.
- **`PREPARE_STRUCTURES_step1/`** (stage 1): Assigns the 10,100 compositions to their blueprints and builds the candidate structures of each material. It also creates `Materials-summary.json`, which later stages update, and sorts the materials by number of structures so that the jobs of stages 2 and 3 can be split up.
- **`ML_RELAXATION_step2/`** (stage 2): Relaxes every candidate structure of every material with an MLIP (MACE-OMAT in production). Small materials are run in batched jobs; large ones are spread over MPI ranks. The relaxation statistics are then gathered into the summary file.
- **`ML_SINGLEPOINT_step3/`** (stage 3): Computes MLIP single-point energies of all relaxed structures (MPI), collects the energies and statistics, and keeps the lowest-energy structure of each material for the following stages.
- **`ML_PHASE_DIAGRAM_step4/`** (stage 4): Extracts the relevant Materials Project phases and recomputes their energies with the MLIP. It builds pymatgen entries for them and for the 10,100 materials, then constructs about 2,450 phase diagrams to obtain each material's energy above hull.
- **`ML_BANDGAP_step5/`** (stage 5): Predicts the HSE-level bandgap of the lowest-energy structure of every material with the MEGNet-mfi_HSE model from `matgl`.
- **`ML_ESW_step6/`** (stage 6): Builds grand-potential phase diagrams in batches (one job per `PD_nb`), merges the raw results and extracts each material's reduction and oxidation limits, i.e. its electrochemical stability window.
- **`ML_IONIC_CONDUCTIVITY_step7/`** (stage 7): Applies the bandgap, hull and window filters to select 399 candidates and runs M3GNet molecular dynamics on them (NpT then NVT). It parses and checks the runs, fits Li mean-squared displacements (He–Mo method) and converts the diffusion coefficients to ionic conductivities.
- **`DIMENSIONALITY_REDUCTION/`**: Computes structural and compositional descriptors of the candidates (distances, ionicities, packing, coordination, ionic radii) and links them to the MD conductivities. It runs a cross-validated regression of σ(Li) and an exhaustive (MPI) search for the feature subsets that best classify superionic conductors by logistic regression.
- **`MLIP_BENCHMARK/`**: Compares several MLIPs with VASP PBE/HSE on a random set of blueprint structures. Covers structure sampling, MLIP relaxations and single points, VASP run preparation, collection of the DFT results, bandgap comparison and parity plots. The `BenchmarkRun` class computes the errors against DFT.
- **`DFT_BENCHMARK/`**: pymatgen scripts that write VASP inputs (PBE relaxation, PBE static, HSE static, with variants for a negative EDIFFG) for the `POSCAR` in the current directory. They are used to compute the DFT reference of the benchmark.
- **`DATAS_MP/`**: Downloads the Materials Project entries and compositions through the API (`MP_API_KEY`). Stage 4 uses them as competing phases.

Stage numbers follow the folder names. Some numbers are skipped in script names (for example there is no `2_` script in `BLUEPRINTS_step0/`); the order in the next section is the order of execution.

## Prerequisites

- Python 3 and the packages listed in [`requirements.txt`](requirements.txt). The versions used for the study are not pinned in this repository; see the note in that file.
- An MPI implementation with `mpi4py` for the scripts marked *(MPI)*, and a SLURM-like scheduler for the job-array style scripts (`bp_id`, `set_id`, `job_id`, `MAT_ID` and `PD_nb` select the unit of work of one job).
- A Materials Project API key in the `MP_API_KEY` environment variable (stage 4 input, `DATAS_MP/0_download_all_MP.py`).
- MLIP weights, which are **not** distributed here: MACE-OMAT (downloaded by `common/universal_model_loader.py` from the URL it contains), the M3GNet and MEGNet models of `matgl`, and, for the benchmark only, CHGNet, MatterSim and DeepMD checkpoints (local paths in `common/universal_model_loader.py`).
- VASP and its pseudopotentials for the DFT reference calculations (`DFT_BENCHMARK/`, `MLIP_BENCHMARK/`); the scripts only write input files and read outputs.

Model and data provenance (model versions, Materials Project release, reference structure) are documented in the Supporting Information of the article.

## Installation and conventions

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/common:$PYTHONPATH"   # shared modules are imported by file name
```

- Every script reads and writes below a relative **`Test/`** directory (the name is hard-coded). Run the scripts from the directory that contains `Test/`.
- Scripts are configured through environment variables, listed below; there is no configuration file.
- Output uses the standard `logging` module, written to the standard output. Set `LOG_LEVEL` (`DEBUG`, `INFO` by default, `WARNING`, `ERROR`) to change the verbosity.
- Example (one MPI job of stage 2, relaxing all structures of one material):

```bash
level=MACE-OMAT job_id=0 mpirun -n 4 python ML_RELAXATION_step2/1_structure-relax-fromML-CPU-PART2and3_mpi.py
```

### Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `bp_id` | stage 0 (scripts 3, 4, 5, 6, 7), stage 1 (script 2) | Blueprint index (position in `combinations_blueprints.json`) |
| `set_id`, `ref_id`, `batch_size`, `max_s` | stage 0 (scripts 5, 6, 7) | Slice index, reference slice index, slice size and total number of structures of a large blueprint |
| `level` | stages 2 and 3, benchmark | Name of the MLIP (for example `MACE-OMAT`) |
| `set_id` | stage 2, PART1 | Job index (0–296) |
| `job_id` | stages 2 and 3, PART2and3 / `SP_mpi.py` | Index of the material in `Materials_ordered_by_nb_stts.npy` |
| `PD_nb` | stage 6, script 1 | Index of the batch of grand-potential phase diagrams |
| `MAT_ID`, `TEMPERATURE` | stage 7, `run_MD_pipeline.py` | Material identifier and MD temperature (K) |
| `NFEATURES`, `STANDARDIZE`, `SUBLATTICE` | `DIMENSIONALITY_REDUCTION/` | Number of features, standardization flag (0/1) and label of the anion-sublattice choice (names the output folder) in the feature-selection scripts |
| `SLURM_CPUS_PER_TASK` | `regression_pipeline_simple.py` | Number of CPUs for the grid search (defaults to the CPU count) |
| `MP_API_KEY` | `DATAS_MP/0_download_all_MP.py` | Materials Project API key |
| `BATCH_ID`, `FMAX`, `MAXSTEPS`, `OPTIMIZER`, `START_RELAX_IF_SP`, `STTfromWHERE`, `cpu_or_gpu`, `relax`, `scaled` | `MLIP_BENCHMARK/ML_structures-universal_calculator.py` | Benchmark batch, optimizer settings, starting structures and run type |
| `LOG_LEVEL` | all scripts | Logging verbosity |

## Pipeline

Each row lists the scripts in order of execution, with the main files they read and write (all below `Test/`).

| Stage | Scripts | Reads | Writes |
|---|---|---|---|
| 0 | `BLUEPRINTS_step0/0_generate_blueprint_dictionaries.py` | — | `BLUEPRINTS_step0/combinations_blueprints.json` |
| 0 | `1_count_nb_combinations_blueprints-40ions.py` (optional count) | `combinations_blueprints.json`, `reference_POSCAR` | log only |
| 0 | `3_generate_blueprints-40ions-group_structures.py` (one job per `bp_id`) | `combinations_blueprints.json`, `reference_POSCAR` | `BLUEPRINTS_step0/ALL_BLUEPRINTS/Blueprint_<bp_id>-structures.txt.gz` |
| 0 | Blueprints too large for script 3: `4_generate_blueprints-40ions-write_on_the_fly-no_group_stts.py`, then `5_splitter…`, `6_comparer…`, `7_merger…` | `combinations_blueprints.json`, `reference_POSCAR` | `Second_batch/Special_<bp_id>-structures.txt.gz` (not grouped), then `Third_batch/Parts/…`, then `ALL_BLUEPRINTS/Blueprint_<bp_id>-structures.txt.gz` |
| 1 | `PREPARE_STRUCTURES_step1/1_how_many_blueprints.py` | `combinations_blueprints.json` | `materials_with_BPid.json` |
| 1 | `2_batch_prepare_stts.py` | `materials_with_BPid.json`, blueprints | `Structures_from_blueprints/Base_<mat_id>-structures.txt.gz` |
| 1 | `3_create_summary_dict.py`, `4_order_materials_by_nb_stts.py` | `Base_*` files | `Materials-summary.json`, `PREPARE_STRUCTURES_step1/Materials_ordered_by_nb_stts.npy` |
| 2 | `ML_RELAXATION_step2/1_structure-relax-fromML-CPU-PART1.py`, then `…PART2and3_mpi.py` *(MPI)* | `Base_*` files, ordered list | `ML_RELAXATION_step2/<MLIP>/<MLIP>_<mat_id>-structures-relaxed.txt.gz`, statistics |
| 2 | `3_update_resume_file_with_relax_stats.py` | statistics | `Materials-summary_step2.json` |
| 3 | `ML_SINGLEPOINT_step3/SP_mpi.py` *(MPI)* | relaxed structures | `ML_SINGLEPOINT_step3/<MLIP>/<MLIP>_<mat_id>-energy.txt`, statistics |
| 3 | `3_update_resume_file_with_SP_stats.py`, `4_extract_energies.py`, `5_structure_ranker.py` | energy files | `Materials-summary_step3.json`, `Materials-energy_<MLIP>.json`, `Structures_ranked_ML/` |
| 4 | `ML_PHASE_DIAGRAM_step4/0_MP_data_extract.py` (needs `DATAS_MP/0_download_all_MP.py`), `1_construct_entries-10100mats.py`, `2_SP_all_materials_from_MP.py`, `3_construct_entries_with_ML-MP.py`, `4_generate_only_matchids-PD.py`, `5_construct_PhaseDiagram.py` | Materials Project snapshot, step-3 results | `Materials-summary_step4.json` (energy above hull) |
| 5 | `ML_BANDGAP_step5/1_bandgap_MEGNet-mfi_HSE.py` | `Materials-summary_step4.json`, ranked structures | `Materials-summary_step5.json` |
| 6 | `ML_ESW_step6/1_batch_construct_GrandPotentialPhaseDiagram-fullML.py`, `2_merge_ESW_datas.py`, `3_extract_ESW.py` | step-4 and step-5 results | `Materials-summary_step6.json` |
| 7 | `ML_IONIC_CONDUCTIVITY_step7/0_apply_filters.py` | `Materials-summary_step6.json` | `ML_IONIC_CONDUCTIVITY_step7/399_candidates.txt` |
| 7 | `run_MD_pipeline.py` (one job per material), then `md_run_status_check.py`, `compute_diffusion_coefs_HeMo_style.py`, `compute_sigma_Li_HeMo_style.py`, `plot_HeMo_style_MSDs.py` | candidates, ranked structures | `MD_analysis_summary_<T>K_HeMo_max_intervals.json`, `sigma_Li_<T>K_calc_M3GNet_HeMo_max_intervals.csv`, MSD plots |
| Descriptors | `DIMENSIONALITY_REDUCTION/halide_features.py`, `get_stts_features.py`, `add_sigmas_to_candidate_features.py`, `ML_IONIC_CONDUCTIVITY_step7/mat_composition_vector.py`, then `regression_pipeline_simple.py` | candidates, relaxed structures, σ file | `Structures_featurized_all_anions_*.csv`, `compositions_vector.npy` |
| Classification | `make_sigma_csv_for_classification.py`, `featurize_stts.py` *(MPI)*, `add_sigmas_to_features_csv.py`, then `select_features_logistic_regression.py` *(MPI)* or `logistic_regression_serial.py` | σ file, `Materials-summary_step6.json`, ranked structures | `Structures_featurized_sigmas_full_anion_sublattice.csv`, `Logreg_model_performances/` |
| Benchmark | `MLIP_BENCHMARK/0_…`, `1a_…`, `1_scale_lattice-…`, `ML_structures-universal_calculator.py`, `prepare_VASP_runs_from_ML_structures.py` with `DFT_BENCHMARK/` inputs, `cp_DFT_relaxed_structures.py`, `compute_bandgaps_MEGNet-mfi_HSE.py`, `write_bandgap_benchmark_json.py`, `parity_plots.py` | blueprint structures, VASP outputs | benchmark JSON files and parity plots under `ML_BENCHMARK/` |

Library modules: `common/`, `BLUEPRINTS_step0/combinatorial_structures_preparation*.py` and `structure_matcher.py`, `DIMENSIONALITY_REDUCTION/features.py`, `mpi_utils.py`, `radii.py`, `utils_logistic_regression.py`, `ML_IONIC_CONDUCTIVITY_step7/diffusivity_analyzer.py`, `md_run_analysis.py`, `md_run_parser.py`, `MLIP_BENCHMARK/benchmark_run.py`, `utils_benchmark.py`.

## Data sources

| Source | Kind | Used by | Included here |
|---|---|---|---|
| Materials Project database | **Dynamic** external source (snapshot downloaded once through the API; its release is recorded in the Supporting Information) | stage 4 | No |
| `BLUEPRINTS_step0/reference_POSCAR` | **Static** reference structure | stage 0 | Yes |
| `DIMENSIONALITY_REDUCTION/radii.json` | **Static** table of ionic radii | descriptors | Yes |
| MLIP weights (MACE, M3GNet, CHGNet, MatterSim, DeepMD, MEGNet) | **Static**, versioned external files | stages 2–7, benchmark | No |

## Reproducibility notes and known limitations

- `BLUEPRINTS_step0/structure_matcher.py` is a re-implementation of the matcher used for the study, based on pymatgen's `StructureMatcher` with default tolerances. The original module is not included because of code corruption error. 
- The initial velocities and the Langevin thermostat of `run_MD_pipeline.py` do not use a fixed random seed; molecular-dynamics results are therefore statistically, not bitwise, reproducible.
- Submission parameters (SLURM, MPI launcher, GPU or CPU) are cluster-specific and are not provided.

## Authors and credits

Code written by Pablo Roseiro, Nicolas Gastellu, Sonia Yousfi, Pierre-Luc Carrier and Yasmine Benabed.

`ML_IONIC_CONDUCTIVITY_step7/diffusivity_analyzer.py` is a modified version of code written by Xingfeng He (Mo group, University of Maryland), distributed under the MIT Licence; the original notice and the reference to cite (He, Zhu, Epstein, Mo, *npj Comput. Mater.* 4, 18 (2018)) are kept in the file.

## Licence

The **source code** (the Python scripts of this repository) is distributed under the **MIT Licence**
(SPDX: `MIT`). The full text is in the file `LICENSE`.

The **data files** are distributed under the **Creative Commons Attribution 4.0
International Licence** (SPDX: `CC-BY-4.0`). The full text is in the file `LICENSE-DATA` and at
https://creativecommons.org/licenses/by/4.0/.

Copyright (c) 2026 Hydro-Québec and the authors.

One file carries its own notice: `ML_IONIC_CONDUCTIVITY_step7/diffusivity_analyzer.py` is a modified
version of code written by Xingfeng He (MoGroup, University of Maryland), released under the MIT
Licence. Its original copyright notice and citation request are kept in the file header.