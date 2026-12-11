from pymatgen.core.structure import Structure
from pymatgen.io.vasp.sets import MPRelaxSet

# Nov 10,2025: user_incar_settings={'NSW':200, 'NELM':300,'NCORE':6,'SYMPREC':1E-6} modified
# to user_incar_settings={'NSW':300, 'NELM':300,'NCORE':6,'SYMPREC':1E-6, 'EDIFF':1E-6}

# Nov 12,2025: user_incar_settings modified to {'NSW':300, 'NELM':300,'NCORE':6,'SYMPREC':1E-6, 'EDIFF':1E-4} (previous runs with 'EDIFF':1E-6 are too slow).

stt = Structure.from_file('POSCAR')

relax = MPRelaxSet(structure=stt,user_incar_settings={'NSW':300, 'NELM':300,'NCORE':6,'SYMPREC':1E-6,'EDIFF':1E-4}) 

relax.write_input('.')

