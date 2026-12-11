# High-throughput discovery of halide solid-state electrolytes

Code accompanying the article:

> **[PAPER TITLE]**
> [Author list]
> *[Journal]* ([year]). DOI: [DOI]

This repository holds the scripts used to screen ~10,100 candidate Li-containing halide and oxyhalide materials
(Li + {Ca, Y, Ti, Zr, Ta, Zn, Al, In, Si, Bi} + {F, Cl, Br, I, O}) as solid-state electrolytes. The pipeline
relies on machine-learned interatomic potentials (MLIPs), with DFT used as a reference.

It is shared to document the methods used in the paper and to support reproducibility. It is **research code
written for a specific HPC cluster, not an installable package**: paths, SLURM settings and container images are
hard-coded and have to be adapted before anything can be rerun (see [Running the code](#running-the-code)).

## Pipeline overview

| Directory | Stage | What it does |
|---|---|---|
| `ML_BENCHMARK/` | MLIP selection | Benchmarks universal MLIPs (CHGNet, M3GNet, MACE-MP, MACE-OMAT, DeePMD, MatterSim) against VASP PBE single points and relaxations on a 1000-structure test set; parity plots. |
| `DFT/` | DFT reference | `pymatgen` `MPRelaxSet` / `MPStaticSet` input generators and the SLURM pipeline (2 + 2 relaxations, then a single point) used for the DFT calculations. |
| `ML_RELAXATION_step2/` | Structure relaxation | MPI-parallel MLIP relaxation of every enumerated structure for each candidate material, plus job-array bookkeeping. |
| `ML_PHASE_DIAGRAM_step4/` | Thermodynamic stability | Builds MLIP-based `ComputedStructureEntry`s for the candidates and the relevant Materials Project phases, then builds the 2450 phase diagrams to get each candidate's energy above hull. |
| `ML_ESW_step7/` | Electrochemical stability window | Grand-potential phase diagrams over Li chemical potentials of 0 to −6 V to extract the reduction and oxidation limits. |
| `ML_IONIC_CONDUCTIVITY_step8/` | Ionic conductivity | MLIP molecular dynamics (NpT Berendsen equilibration, then an NVT Langevin production run), MD parsing and validation, mean-squared-displacement fitting, and Li-ion diffusivity and conductivity (σ<sub>Li</sub> at 300 K). |
| `DIMENSIONALITY_REDUCTION/` | Descriptor analysis | Structural and compositional featurization, exhaustive feature-subset logistic regression (and other regressors) to classify high/low-σ<sub>Li</sub> materials, SHAP and drop-feature analyses, and the scripts behind the paper figures. |

The step numbers in the directory names follow the internal numbering of the full pipeline. Stages that are not
included here (steps 1, 3, 5 and 6) [briefly describe them or state where they are documented, e.g. structure
enumeration, ranking and band-gap prediction].

`ML_PHASE_DIAGRAM_step4/README.txt` and `ML_ESW_step7/README.txt` describe those steps in more detail.

## Requirements

Python ≥ 3.9 (Python 3.11 was used for the analysis scripts). Main dependencies:

- `numpy`, `scipy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `tqdm`
- `pymatgen`, `monty`, `ase`
- `mpi4py` (for the MPI-parallel scripts)
- MLIP packages for the stages that use them: `torch`, `chgnet`, `matgl` (M3GNet), `mace-torch`, `mattersim`, `deepmd-kit`
- SHAP values for the linear models are computed directly in `shap_distributions.py`, so the `shap` package is not needed.
- `qcnico`: a personal plotting/utility package used by some figure scripts (`qcnico.plt_utils`). [Add install instructions or a link.]

DFT calculations require a licensed VASP installation and the PBE PAW pseudopotentials.

On the cluster, the MLIP and MPI jobs ran inside Apptainer containers. [Optionally: list exact package versions or
provide an `environment.yml`.]

## Running the code

The scripts were run on an HPC cluster with SLURM, so expect to change the following before using them:

- **Absolute paths.** Most scripts define their working directories as module-level constants (`MAIN_DIR`,
  `main_directory`, `DFT_DIR`, `PARENT_DIR`, …) pointing to the cluster file system or a local data copy. Change these
  to your own locations.
- **SLURM scripts** (`*.sh`, `*.template`): partitions, accounts, resource requests and Apptainer image paths are
  specific to our clusters.
- **Shared helper modules.** `universal_structure_opener.py` and `universal_model_loader.py` (in
  `ML_PHASE_DIAGRAM_step4/`) are imported by scripts in other directories. Add that directory to `PYTHONPATH` or copy
  the modules next to the script you run.
- **Environment variables.** Several scripts read their parameters from the environment rather than from the command
  line (e.g. `MAT_ID`, `PD_nb`, `SUBLATTICE`, `STTS_FROM`, `NFEATURES`). See the matching submission script for
  the expected values.

Numbered scripts (`0_…`, `1_…`, …) within a directory are meant to be run in that order.

## Data

The input structures, MLIP and DFT outputs, and intermediate files (JSON entries, MD trajectories, feature tables)
are not included in this repository because of their size. [They are available at: DATA REPOSITORY / DOI.]

`DIMENSIONALITY_REDUCTION/` includes the small CSV tables and exported figure data behind some of the paper figures
(`*_origin.csv`, with notes in `*_origin_notes.txt`).

## Third-party code

`ML_IONIC_CONDUCTIVITY_step8/diffusivity_analyzer.py` is a modified version of
[`aimd/diffusion.py`](https://github.com/mogroupumd/aimd) by Xingfeng He (Yifei Mo group, University of Maryland),
distributed under the MIT License.

The DFT input scripts and SLURM templates are adapted from scripts provided by the Hydro-Québec team.

## Citation

If you use this code, please cite:

```bibtex
@article{[KEY],
  title   = {[PAPER TITLE]},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]},
  doi     = {[DOI]}
}
```

## License

[LICENSE — e.g. MIT. See `LICENSE`.]

## Contact

[Corresponding author name and email]
