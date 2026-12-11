"""__author__ = Hydro-Québec

Create input files for a static DFT calculation as defined by HQ team (provided by Pablo Roseiro).
This file is used for SP calculations.
"""
import os

from pymatgen.core.structure import Structure
from pymatgen.io.vasp.outputs import BSVasprun
from pymatgen.io.vasp.sets import MPStaticSet

mat_id = os.environ['MAT_ID']

# Check if it's the very first calculation or if there was other before
if not os.path.exists('vasprun.xml'):
    stt = Structure.from_file('POSCAR')
    static = MPStaticSet(structure=stt)
    static = MPStaticSet(structure=stt,user_incar_settings={'NELM':300,'NCORE':6,'SYMPREC':1E-6,'ISYM':0}) 
else:
    bsvrun = BSVasprun('vasprun.xml')
    stt = bsvrun.final_structure
    bandgap = bsvrun.get_band_structure().get_band_gap()['energy']

    static = MPStaticSet(structure=stt)
    if bandgap > 0.1:
        static = MPStaticSet(structure=stt,user_incar_settings={'NELM':300,'NCORE':6,'SYMPREC':1E-6,'ISYM':0})
    else:
        static = MPStaticSet(structure=stt,user_incar_settings={'NELM':300,'NCORE':6,
                                                              'SYMPREC':1E-6,'ISMEAR':1,'ISYM':0})
static.write_input('.')

