from pymatgen.core.structure import Structure
from pymatgen.io.vasp.sets import MPStaticSet

stt = Structure.from_file('POSCAR')

static = MPStaticSet(structure=stt, user_incar_settings={'NELM':300,'NCORE':6,'SYMPREC':1E-6})

static.write_input('.')

