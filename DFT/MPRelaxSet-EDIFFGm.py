"""__author__ = Pablo Roseiro

Modified by Sonia Yousfi following Yasmine Benabed's recommendations 
Implementation defined by HQ team (provided by Pablo Roseiro) of VaspInputSet utilizing 
parameters in the public Materials Project.
This script is used for structure optimization calculations.
"""
import os

from pymatgen.core.structure import Structure
from pymatgen.io.vasp.outputs import BSVasprun
from pymatgen.io.vasp.sets import MPRelaxSet

# Nov 10, 2025: NSW: 500 --> NSW:300;     NELM: 100 --> NELM: 300
# EDIFFG = -0.1 or -0.05 --> -0.001; IBRION = 2 --> 1

mat_id = os.environ['MAT_ID']

NSW = 300
NELM = 300
SYMPREC = 1E-6
EDIFFG = -0.05
NCORE = 6
ISYM = 0
ALGO = "Normal"
LREAL = False
IBRION = 1

settings={'NSW': NSW, 'NELM': NELM, 'NCORE': NCORE, 'SYMPREC': SYMPREC, 'ISYM': ISYM, 'EDIFFG': EDIFFG, 'ALGO': ALGO, 'LREAL': LREAL, 'IBRION': IBRION}

# Check if it's the very first calculation or if there was other before
if not os.path.exists('vasprun.xml'):
    stt = Structure.from_file('POSCAR')
    relax = MPRelaxSet(structure=stt,user_incar_settings=settings) 
else:
    try:
        bsvrun = BSVasprun('vasprun.xml')
        stt = bsvrun.final_structure
        bandgap = bsvrun.get_band_structure().get_band_gap()['energy']

        relax = MPRelaxSet(structure=stt)
        if bandgap > 0.1:
            relax = MPRelaxSet(structure=stt,user_incar_settings=settings)
        else:
            relax = MPRelaxSet(structure=stt,user_incar_settings=settings | {'ISMEAR': 1})
    except:
        stt = Structure.from_file('POSCAR')
        relax = MPRelaxSet(structure=stt,user_incar_settings=settings)
        

relax.write_input('.')

