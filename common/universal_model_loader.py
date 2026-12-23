"""Load any of the supported MLIPs (MACE, CHGNet, MatterSim, DeepMD, matgl models) as an ASE calculator and run relaxations or single points with it."""

from pymatgen.io.ase import AseAtomsAdaptor
from ase.filters import FrechetCellFilter
# Pablo Roseiro: June 16, 2025. There is a warning with scipy logm.
import warnings
warnings.filterwarnings("ignore")
# Pablo Roseiro: June 15, 2025.
import torch
from logging_utils import get_logger
logger = get_logger(__file__)
# Check if GPU is available. If yes, make sure default_devices in torch is cuda.
device = 'cpu'
if torch.cuda.is_available():
    logger.info('GPU is available: %s', torch.cuda.is_available())
    torch.set_default_device('cuda')
    device = 'cuda'


def model_loader(level):
    """
    Pablo Roseiro: June 16, 2025.
    This is a helper function to quickly get a ASE MLIP calculator depending on the string  

    Inputs:
        level: str. Name of the model.
    Returns:
        calc: calc. MLIP model that can be used as an ASE calculator (atoms.calc = calc).
    """
    ## MACE suite
    if level in ["MACE-MP", "MACE-OMAT"]:
        from mace.calculators import mace_mp
        if level == "MACE-OMAT":
            mace_model = "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-medium.model"
        else:
            mace_model = None # Uses the default "medium-mpa-0" MACE model
        return mace_mp(model=mace_model, default_dtype="float32")
    ## CHGNet
    if level == 'CHGNet':
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator()
    ## MatterSim
    if level == 'MatterSim':
        from mattersim.forcefield.potential import MatterSimCalculator
        return MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=device)
    ## Deepmd suite
    if 'DeepMD' in level:
        from deepmd.calculator import DP
        if 'openlam' in level:
            return DP(model="Test/DeepMD_files/2025-01-10-dpa3-openlam.pth")
        else:
            return DP(model="Test/DeepMD_files/2025-01-10-dpa3-mptrj.pth")
    ## matgl suite
    import matgl
    from matgl.ext.ase import PESCalculator
    matgl_models = {
        "M3GNet-PES": "M3GNet-MP-2021.2.8-PES",
        "M3GNet-DIRECT-PES": "M3GNet-MP-2021.2.8-DIRECT-PES",
        "CHGNet-MPtrj-PES-2.7M": "CHGNet-MPtrj-2023.12.1-2.7M-PES",
        "CHGNet-MPtrj-PES-11M": "CHGNet-MPtrj-2024.2.13-11M-PES",
    }
    if level not in matgl_models:
        list_models = ["MACE-MP", "MACE-OMAT", "CHGNet", "MatterSim", "DeepMD-openlam", "DeepMD-mptrj"] + list(matgl_models)
        raise ValueError(f"Unknown model type: {level}, please provide one from this list: {list_models}.")
    model = matgl.load_model(matgl_models[level])
    if device == 'cuda':
        model = model.to('cuda')
    # June 07, 2025: Thanks to Sonia Yousfi, need to set stress_unit otherwise produces stresses in GPa by default.
    return PESCalculator(potential=model, stress_unit= "eV/A3")

class calculator_loader:
    """
    Pablo Roseiro: June 16, 2025.
    This class allows to run a structure relaxation or single point using a MLIP calculator with ASE.

    Inputs:
        relax: bool. Whether to relax the structure. 
        model: calc. MLIP model that can be used as an ASE calculator (atoms.calc = calc).
    Args:
        relaxer: str. ASE relaxer type. FIRE or LBFGS. Default is FIRE.
    Returns:
        energy: float. Energy predicted by the MLIP.
        structure: Structure. Structure after relaxation (relax=True) or untouched (relax=False).
        number_of_steps: int. Number of relaxation steps. 1 if relax=False.
    """
    def __init__(self,relax, model, relaxer='FIRE'):
        self.model = model
        if relax:
            if relaxer == 'FIRE':
                from ase.optimize import FIRE
                self.relaxer = FIRE
            elif relaxer == 'LBFGS':
                from ase.optimize import LBFGS
                self.relaxer = LBFGS
            elif relaxer == 'BFGS':
                from ase.optimize import BFGS
                self.relaxer = BFGS
            elif relaxer == 'BFGSLineSearch':
                from ase.optimize import BFGSLineSearch
                self.relaxer = BFGSLineSearch
            elif relaxer == 'GPMin':
                from ase.optimize import GPMin
                self.relaxer = GPMin
            elif relaxer == 'MDMin':
                from ase.optimize import MDMin
                self.relaxer = MDMin
            elif relaxer == 'SciPyFminBFGS':
                from ase.optimize.sciopt import SciPyFminBFGS
                self.relaxer = SciPyFminBFGS
            elif relaxer == 'SciPyFminCG':
                from ase.optimize.sciopt import SciPyFminCG
                self.relaxer = SciPyFminCG
            else:
                relaxer_list = ["FIRE","LBFGS","BFGS","BFGSLineSearch","GPMin","MDMin","SciPyFminBFGS","SciPyFminCG"]
                raise ValueError(f"{relaxer} is not defined. Please modify the code, or use: {relaxer_list}.")
            self.calculator = self.Relax
        else:
            self.calculator = self.SinglePoint

    def calculate(self,structure,fmax=0.05,steps=1000,verbose=False):
        """
        Args:
            fmax: float. force convergence threshold. Default is 0.05.
            steps: int. Maximum number of steps for ASE.
            verbose: bool | str. Whether to print the details of the relaxation to sys. If a string, this will write to a file. Default is False
        """
        self.verbose = verbose
        self.fmax = fmax
        self.steps = steps
        return self.calculator(structure=structure)

    def SinglePoint(self,structure):
        ase_adaptor = AseAtomsAdaptor()
        # Tranform pymatgen Structure to ASE atoms
        atoms = ase_adaptor.get_atoms(structure)
        # Add the calculator to atoms
        atoms.calc = self.model
        # SP calculation: Energy
        return atoms.get_potential_energy(), structure, 1

    def Relax(self,structure):
        ase_adaptor = AseAtomsAdaptor()
        # Tranform pymatgen Structure to ASE atoms
        atoms = ase_adaptor.get_atoms(structure)
        # Add the calculator to atoms
        atoms.calc = self.model
        # Apply a filter to allow relaxation of positions AND lattice
        atoms = FrechetCellFilter(atoms)
        # Relaxation. Logfile=None does not save the iterations.
        if not self.verbose:
            dyn = self.relaxer(atoms,logfile=None)
        else:
            if type(self.verbose) == str:
                dyn = self.relaxer(atoms,logfile=self.verbose)
            else:
                dyn = self.relaxer(atoms)
        dyn.run(fmax=self.fmax,steps=self.steps)
        # Get the atoms from FrechetCellFilter
        atoms = atoms.atoms
        # SP calculation: Energy
        return atoms.get_potential_energy(), ase_adaptor.get_structure(atoms), dyn.get_number_of_steps()




