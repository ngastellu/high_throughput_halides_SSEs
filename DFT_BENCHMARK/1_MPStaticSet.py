"""Write the VASP input files of a PBE single-point (static) calculation for the structure in ./POSCAR, with pymatgen's MPStaticSet and INCAR overrides."""

from pymatgen.core.structure import Structure
from pymatgen.io.vasp.sets import MPStaticSet

stt = Structure.from_file('POSCAR')

static = MPStaticSet(structure=stt, user_incar_settings={'LWAVE':True,'LCHARG':True,'NCORE':8,'SYMPREC':1E-6,'NELMIN':5,'NELM':300})

static.write_input('.')




