# This script predicts the HSE bandgap of the 10100 materials using MEGNet-mfi_HSE

"""Stage 5 - predict the HSE bandgap of the 10100 materials with MEGNet-mfi_HSE; writes Materials-summary_step5.json."""

from monty.serialization import dumpfn, loadfn
from universal_structure_opener import structure_opener
import os
import torch
import matgl

# Use the HSE prediction of MEGNet-mfi
relaxer_MLIP = 'MACE-OMAT'
model = matgl.load_model("MEGNet-MP-2019.4.1-BandGap-mfi")
graph_idx, method = (2, "HSE") #using the HSE option of MEGNet (Model version trained on HSE data)
graph_attrs = torch.tensor([graph_idx])
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
main_directory = os.path.join('Test')
current_directory = os.path.join(main_directory,'ML_BANDGAP_step5')
stts_directory = os.path.join(main_directory,'Structures_ranked_ML')
data = loadfn(os.path.join(main_directory,'Materials-summary_step4.json'))

for mat_id in data['mat_id']:
    stt = structure_opener(os.path.join(stts_directory,f'{relaxer_MLIP}_{mat_id}-structure-relaxed.txt.gz'),oxidation_dict=oxidation_dict)[0]
    # Predict bandgap
    bandgap = model.predict_structure(structure=stt, state_attr=graph_attrs)
    # Save it
    data['mat_id'][mat_id]['bandgap_MEGNet-HSE'] = float(bandgap)

# Update the resume file
dumpfn(data,os.path.join(main_directory,'Materials-summary_step5.json'))




