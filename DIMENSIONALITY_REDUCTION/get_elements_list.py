import json
import re
from pathlib import Path
from collections import Counter
import pandas as pd


def remove_digits(text):
    return re.sub(r'\d', '', text)

summary_json = Path('~/scratch/phase2-resume_v7.json').expanduser()
sigmas_csv = Path('~/scratch/DIMENSIONALITY_REDUCTION/sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv').expanduser()
comps_csv = Path('~/scratch/DIMENSIONALITY_REDUCTION/compositions_fractions_all_mats.csv').expanduser()
df = pd.read_csv(sigmas_csv)
mat_ids = [str(i) for i in df['mat_id']]

dat = json.load(summary_json.open())['mat_id']

counter = Counter(remove_digits(dat[mat_ids[0]]['composition']).split())

for mat_id in mat_ids[1:]:
    counter.update(remove_digits(dat[mat_id]['composition']).split())

elements_present = set(counter.elements())

print(elements_present)


df_comps = pd.read_csv(comps_csv)
elements_in_comp_df = {c[1:] for c in df_comps.columns[1:]}

print(elements_in_comp_df)

sets_match = (elements_in_comp_df == elements_present)
print(f'{sets_match = }')
if not sets_match:
    print('Symmetric difference = ', elements_present ^ elements_in_comp_df)