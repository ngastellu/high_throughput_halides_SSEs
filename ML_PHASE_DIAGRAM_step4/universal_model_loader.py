from pymatgen.io.ase import AseAtomsAdaptor
from ase.optimize import LBFGS,FIRE
from ase.filters import FrechetCellFilter
# Pablo: June 16, 2025. There is a warning with scipy logm.
import warnings
warnings.filterwarnings("ignore")
# Pablo: June 15, 2025.
import torch
# Check if GPU is available. If yes, make sure default_devices in torch is cuda.
device = 'cpu'
if torch.cuda.is_available():
    print('GPU is available:',torch.cuda.is_available(),flush=True)
    torch.set_default_device('cuda')
    device = 'cuda'


def model_loader(level): 
    """
    Pablo: July 17, 2025. Update to allow case insensitive matching.
    Pablo: June 16, 2025.
    This is a helper function to quickly get a ASE MLIP calculator depending on the string  

    Inputs:
        level: str. Name of the model.
    Returns:
        calc: calc. MLIP model that can be used as an ASE calculator (atoms.calc = calc).
    """
    # https://stackoverflow.com/questions/6797984/how-do-i-lowercase-a-string-in-python
    level_low = level.casefold()
    ## MACE suite
    if level_low in ["mace-mp", "mace-omat"]:
        from mace.calculators import mace_mp
        if level_low == "mace-omat":
            mace_model = "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-medium.model"
        else:
            mace_model = None # Uses the default "medium-mpa-0" MACE model
        return mace_mp(model=mace_model, default_dtype="float32")
    ## CHGNet
    if level_low == 'chgnet':
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator()
    ## MatterSim
    if level_low == 'mattersim':
        from mattersim.forcefield.potential import MatterSimCalculator
        return MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=device)
    ## Deepmd suite
    if 'deepmd' in level_low:
        from deepmd.calculator import DP
        if 'openlam' in level_low:
            return DP(model="/gpfs/groups/gc098/dm8343/DeepMD_files/2025-01-10-dpa3-openlam.pth")
        else:
            return DP(model="/gpfs/groups/gc098/dm8343/DeepMD_files/2025-01-10-dpa3-mptrj.pth")
    ## matgl suite
    import matgl
    from matgl.ext.ase import PESCalculator
    if level_low == "m3gnet-pes":
        model = matgl.load_model("M3GNet-MP-2021.2.8-PES")
    elif level_low == "m3gnet-direct-pes":
        model = matgl.load_model("M3GNet-MP-2021.2.8-DIRECT-PES")
    elif level_low == "chgnet-mptrj-pes-2.7m":
        model = matgl.load_model("CHGNet-MPtrj-2023.12.1-2.7M-PES")
    elif level_low == "chgnet-mptrj-pes-11m":
        model = matgl.load_model("CHGNet-MPtrj-2024.2.13-11M-PES")
    if device == 'cuda':
        model = model.to('cuda')
    if model is None:
        list_models = ["mace-mp", "mace-omat", "chgnet", "mattersim", \
                "deepmd-openlam", "deepmd-mptrj", "m3gnet-pes", "m3gnet-direct-pes", \
                "chgnet-mptrj-pes-2.7m", "chgnet-mptrj-2024.2.13-11m-pes"]
        raise ValueError(f"Unknown model type: {level}, please provide one from this list: {list_models} (case insensitive).")
    # June 07, 2025: Thanks to Sonia, need to set stress_unit otherwise produces stresses in GPa by default. 
    return PESCalculator(potential=model, stress_unit= "eV/A3")

class calculator_loader:
    """
    Pablo: June 16, 2025.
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

