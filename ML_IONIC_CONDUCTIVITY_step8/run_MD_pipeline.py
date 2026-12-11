# Nico May 25, 2026
# This scripts does two ML molecular dynamics runs:
# - NpT equilibration (Berendsen)
# - NVT production run (Langevin)
# It checks for output files from a previous run to avoid restarting from scratch.
relaxer_MLIP = 'MACE-OMAT'
############################################################################
## TORCH
import torch
# Check if running on a GPU
if torch.cuda.is_available():
    torch.set_default_device("cuda")    
    print('Cuda:',torch.cuda.is_available(),flush=True)
############################################################################
## PYMATGEN
from pymatgen.io.ase import AseAtomsAdaptor
############################################################################
## MATGL
# From https://mace-docs.readthedocs.io/en/latest/guide/foundation_models.html
import matgl
from matgl.ext.ase import MolecularDynamics
############################################################################
## ASE
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase import units
from ase.md import MDLogger
from ase.io import Trajectory
############################################################################
## SYSTEM
import os
import sys
import shutil
from datetime import datetime
import time
from pathlib import Path
import subprocess as sbp
from universal_structure_opener import structure_opener
############################################################################
# Custom progress-checking class
from md_run_status_check import MDRunStatusCheck
############################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yy1098/')
current_directory = os.path.join(main_directory,'ML_IONIC_CONDUCTIVITY_step8')
stts_directory = os.path.join(main_directory,'Structures_ranked_ML')
cwd = Path.cwd()
############################################################################
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
############################################################################
mat_id = str(os.environ['MAT_ID'])
T = int(os.environ['TEMPERATURE']) # in K
############################################################################
# M3GNet-PES potential
M3GNet_PES = matgl.load_model("M3GNet-MP-2021.2.8-PES")
# Time step in fs/step (because matgl converts it into ase units inside the MolecularDynamics class)
timestep = 2.0 
# Friction parameter for Langevin NVT
friction = 1e-3

nsteps_NpT = 10000
nsteps_NVT = 500000

traj_freq_NpT = 1000
traj_freq_NVT = 100

log_freq_NpT = 10
log_freq_NVT = 10

t_final_NVT = nsteps_NVT * timestep / 1000 # in ps
############################################################################
def check_crash(mat_id, T):
    """Determines whether to:
        a) restart NVT
        b) restart NpT
        c) start from scratch
        d) not run anything at all because NVT run already completed.
    If the sim has indeed crashed, this also returns the number of steps have ran successfully."""

    mdrun = MDRunStatusCheck(mat_id, T)
    nsteps_ran = mdrun.total_steps_ran() 

    if mdrun.logfile is None:
        return 'scratch', 0
    elif mdrun.logfile.name == 'md.logfile':
        if nsteps_ran < nsteps_NVT:
            return 'NVT', nsteps_ran
        else:
            return None, nsteps_ran
    elif mdrun.logfile.name == 'md_npt.logfile':
        if nsteps_ran < nsteps_NpT:
            return 'NpT', nsteps_ran
        elif nsteps_ran == nsteps_NpT: # scenario where run crashed just as NpT equilibration finished running
            return 'NVT', 0 
        else:
            message = f"""\n!!! [check_crash] Logfile is {mdrun.logfile} yet {nsteps_ran = } which exceeds {nsteps_NpT = } !!!
            Treating this as a NVT run with incorrectly named output files.
            Copying {mdrun.logfile.stem}.* to md.*\n"""

            print(message, flush=True)
            with open(cwd / 'notes.txt','w') as fo: 
                fo.write(datetime.now().isoformat(sep=' ', timespec='seconds'))
                fo.write(message)
            shutil.copy(mdrun.logfile, cwd / 'md.logfile')
            shutil.copy(mdrun.traj, cwd / 'md.traj')
            return 'NVT', nsteps_ran
    else:
        message = f"""[check_crash] !!! Unexpected {mdrun.logfile = } !!!
        Restarting from scratch."""

        print(message, flush=True)
        with open(cwd / 'notes.txt','w') as fo: 
            fo.write(datetime.now().isoformat(sep=' ', timespec='seconds'))
            fo.write(message)
        return 'scratch', 0

def load_supercell_from_relaxed():
    # Load the ML relaxed structure
    stt = structure_opener(filename=os.path.join(stts_directory,f'{relaxer_MLIP}_{mat_id}-structure-relaxed.txt.gz'),oxidation_dict=oxidation_dict)[0]
    # Make a supercell
    stt = stt.make_supercell([6,3,3])
    # Transform pymatgen.Structure to ase.Atoms
    ase_adaptor = AseAtomsAdaptor()
    atoms = ase_adaptor.get_atoms(stt)
    return atoms

def copy_crashed():
    """Copies outputs of previous dir into new folder to avoid overwriting them (just in case)."""
    crashed_folders = list(Path.cwd().glob('crashed-*'))
    icrash = len(crashed_folders) + 1
    crashed_dir = Path(f'crashed-{icrash}') # dir that will contain previous traj that crashed
    print(f'Copying previous NVT run outputs to {crashed_dir}')
    Path.mkdir(crashed_dir)
    for logfile in Path.cwd().glob('*.log*'):
        # logfile.rename(crashed_dir / logfile.name)
        shutil.copy(logfile, crashed_dir)
    for trajfile in Path.cwd().glob('*.traj'):
        shutil.copy(trajfile, crashed_dir)
    return crashed_dir


def get_last_frame(trajfile):
    prev_traj = Trajectory(trajfile)
    atoms = prev_traj[-1]
    return atoms

def find_last_save(nsteps, traj_freq):
    return int(nsteps // traj_freq) * traj_freq

####################################################################################################
# ***** DEPRECATED *****
# We now copy the entire logfile upon restarting. The code in MDRunStatusCheck
# knows how to ignore logged steps after the last saved frame.
####################################################################################################
def copy_logfile(old_logfile, nsteps_ran, log_freq):
    """Copies contents of old logfile into new logfile (up until the last saved frame in the trajectory)
    so that the new logfile is consistent with trajfile being appended to."""
    new_logfile = old_logfile.name
    nb_log_lines_copy = int(nsteps_ran / log_freq) + 2 # add 1 for header, 1 for frame 0
    with open(new_logfile, 'w') as fo:
        sbp.run(f'head -n {nb_log_lines_copy} {old_logfile}', shell=True, text=True, stdout=fo)


def run_MD(atoms, T, mdtype, start=0, end=10000):
    if torch.cuda.is_available():
        atoms.calc = M3GNet_PES.cuda()
    else:
        atoms.calc = M3GNet_PES

    MaxwellBoltzmannDistribution(atoms, temperature_K=T)
    nsteps = end - start
    print(f'Running MD traj for {nsteps = }', flush=True)
    if nsteps == 0:
        print('No more steps to run!', flush=True)
        return None
    if mdtype == 'NpT':    
        dyn = MolecularDynamics(atoms,
                potential=M3GNet_PES,
                ensemble='npt_berendsen',
                timestep=timestep, # multiplication by units.fs is done by the `MolecularDynamics` constructor
                temperature=T, 
                pressure=1.01325 * units.bar, # multiplication/division by units.bar is NOT done by the `MolecularDynamics` constructor
                friction=friction,
                compressibility_au=9.14e-5 / units.bar, #double the compressibility of water
                )
        trajfile = 'md_npt.traj'
        traj_freq = traj_freq_NpT
        logfile = 'md_npt.logfile'
        log_freq = log_freq_NpT
    elif mdtype == 'NVT':
        dyn = MolecularDynamics(atoms,
                potential=M3GNet_PES,
                ensemble='nvt_langevin',
                timestep=timestep, # multiplication by units.fs is done by the `MolecularDynamics` constructor
                temperature=T, 
                friction=friction
                )
        trajfile = 'md.traj'
        traj_freq = traj_freq_NVT
        logfile = 'md.logfile'
        log_freq = log_freq_NVT
    else:
        raise ValueError(f'Invalid value for argument mdtype: {mdtype}.\nMust be "NpT" or "NVT".')
    
    # If continuing pre-existing trajectory, append to traj/logfiles
    if start > 0:
        write_mode = 'a'
    else:
        write_mode = 'w'
    
    t_start = time.perf_counter()
    dyn.dyn.attach(MDLogger(dyn.dyn, atoms, 
                        logfile=logfile,
                        stress=False,
                        peratom=False,
                        mode=write_mode), interval=log_freq)
    # attach the trajectory: md.traj. Save data of every traj_freq steps
    traj = Trajectory(filename=trajfile,mode=write_mode,atoms=atoms,properties=['energy','forces','stress'])
    dyn.dyn.attach(traj,interval=traj_freq)
    dyn.run(nsteps)
    t_end = time.perf_counter()
    print(f'{mdtype} MD finished in: ', t_end - t_start, flush=True)
    traj.close()


################################# MAIN ###########################################

if __name__ == "__main__":
    print('*' * 10)
    print(f'{mat_id = }')
    print(f'{T = }')
    restart_type, nsteps_ran = check_crash(mat_id, T)
    print('*' * 10)
    print(f'{restart_type = }', flush=True)
    print(f'{nsteps_ran = }', flush=True)
    print('*' * 10)

    if restart_type is None:
        print(f'Run in {cwd} already finished!')
        sys.exit()
    elif restart_type == 'scratch':
        atoms = load_supercell_from_relaxed()
        run_MD(atoms, T, mdtype='NpT', start=0, end=nsteps_NpT)
        
        atoms = get_last_frame(cwd / 'md_npt.traj') 
        run_MD(atoms, T, mdtype='NVT', start=0, end=nsteps_NVT)
    else:
        crashed_dir = copy_crashed() 
        if restart_type == 'NpT':
            last_save = find_last_save(nsteps_ran, traj_freq_NpT)
            print(f'Last saved step = {last_save}', flush=True)
            old_logfile = crashed_dir / 'md_npt.logfile'
            prev_trajfile = 'md_npt.traj'
            atoms = get_last_frame(prev_trajfile) 
            #copy_logfile(old_logfile, nsteps_ran, log_freq_NpT)
            NpT_start = last_save
            run_MD(atoms, T, mdtype='NpT', start=NpT_start, end=nsteps_NpT)

            atoms = get_last_frame(cwd / 'md_npt.traj') 
            run_MD(atoms, T, mdtype='NVT', start=0, end=nsteps_NVT)
        elif restart_type == 'NVT':
            last_save = find_last_save(nsteps_ran, traj_freq_NVT)
            print(f'Last saved step = {last_save}', flush=True)
            old_logfile = crashed_dir / 'md.logfile'
            prev_trajfile = 'md.traj'
            tfreq = traj_freq_NVT
            lfreq = log_freq_NVT 
            atoms = get_last_frame(prev_trajfile) 
            #copy_logfile(old_logfile, nsteps_ran, log_freq_NVT)
            run_MD(atoms, T, mdtype='NVT', start=last_save, end=nsteps_NVT)
