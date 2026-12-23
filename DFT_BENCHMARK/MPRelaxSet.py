"""Write the VASP input files of a PBE relaxation for the structure in ./POSCAR, with pymatgen's MPRelaxSet and INCAR overrides."""

from pymatgen.core.structure import Structure
from pymatgen.io.vasp.sets import MPRelaxSet

stt = Structure.from_file('POSCAR')

relax = MPRelaxSet(structure=stt,user_incar_settings={'NSW':300, 'NELM':300,'NCORE':6,'SYMPREC':1E-6,'EDIFF':1E-4})

relax.write_input('.')




