"""Write the VASP input files of an HSE single-point calculation for the structure in ./POSCAR, with pymatgen's MPHSERelaxSet and INCAR overrides."""

from pymatgen.core.structure import Structure

from pymatgen.io.vasp.sets import MPHSERelaxSet


stt = Structure.from_file('POSCAR')


static = MPHSERelaxSet(structure=stt, user_incar_settings={'NCORE':6,'LASPH':True,'SYMPREC':1E-6,'NSW':0,'NELMIN':5,'NEDOS':2000,'ISYM':0,'NELM':200,'LCHARG':False},user_potcar_functional='PBE_54')

static.write_input('.')




