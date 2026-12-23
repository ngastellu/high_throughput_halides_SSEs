# Pablo Roseiro: July 16, 2025
# This script allows to download all of MP.
# /!\ Should be done once every big changes (or every ~3-6 months), this is long and expensive! /!\
# https://docs.materialsproject.org/downloading-data/using-the-api/tips-for-large-downloads
# Note: If you use MPRester to query for some materials, add "include_gnome=True" as it'll include GNoMe materials.
##########################################################################
"""Download the Materials Project entries (needs the MP_API_KEY environment variable) to Test/all_materials_from_MP.json and Test/all_materials_from_MP_only_compositions.json."""

from mp_api.client import MPRester
import os
from monty.serialization import dumpfn
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
main_directory = os.path.join('Test')
MP_directory = os.path.join(main_directory,'DATAS_MP')
os.makedirs(MP_directory, exist_ok=True)
##########################################################################
MP_API_KEY = os.environ['MP_API_KEY']


with MPRester(MP_API_KEY) as mpr:
    docs = mpr.materials.summary.search()

logger.info(f'Download successful, found: {len(docs)} materials from MP!')

logger.info('Processing the MP DB to only keep the important informations')
big_dict = {}
for entry in docs:
    mpid = str(entry.material_id)
    stt = entry.structure
    composition = str(stt.composition)
    elements = [str(i) for i in entry.elements]
    bandgap = entry.band_gap
    efermi = entry.efermi
    ehull = entry.energy_above_hull
    energy = entry.energy_per_atom
    eform = entry.formation_energy_per_atom
    db_ids = entry.database_IDs

    big_dict[mpid] = {'composition':composition,
                      'elements':elements,
                      'structure': stt,
                      'energy_per_atom': energy,
                      'energy_above_hull_per_atom': ehull,
                      'formation_energy_per_atom': eform,
                      'bandgap': bandgap,
                      'E_fermi': efermi,
                      'database_ids':db_ids
                      }
logger.info('All entries processed!')
logger.info('Start saving to a json file')
dumpfn({'mp-id':big_dict},os.path.join(MP_directory,'all_materials_from_MP.json'))
logger.info('Saving finished!')

logger.info('Saving a composition only version of MP DB')
comp_dict = {}
for mpid in big_dict:
    comp_dict[mpid] = {'composition':big_dict[mpid]['composition'], 'elements':big_dict[mpid]['elements']}

dumpfn({'mp-id':comp_dict},os.path.join(MP_directory,'all_materials_from_MP_only_compositions.json'))
logger.info('Final saving finished!')




