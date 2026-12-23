"""Variant of combinatorial_structures_preparation.py that writes the structures as they are generated, to limit memory use for large blueprints."""

import uuid
from datetime import datetime

from pymatgen.core.periodic_table import Specie
from pymatgen.core import Structure, get_el_sp

from itertools import combinations
from math import comb
import numpy as np
from logging_utils import get_logger
logger = get_logger(__file__)

__author__ = "Pablo Roseiro"


################################################################################
################################################################################

class StructuresSubstitutionPreparation:
    '''
    Pablo Roseiro: July 25, 2025
    Addition of size_of_list_before_write to replace "1000". Allows the user to chose when to write the files and refresh the list (free memory).

    Pablo Roseiro: July 24, 2025
    Addition of unit_cell_size to replace "10" in len(stt)/10 -> len(stt)/self.unit_cell_size.
    Addition of check_unit_cell_size to check if unit_cell_size == len(structure.copy().get_primitive_structure()).
    
    Pablo Roseiro: July 21, 2025
    This code is a modified version of combinatorial_structures_preparation.py to allow on-the-fly writing of structures, when the number of generated structures is too high (more than 200,000 structures).
    Changes: 
    - Removal of uniq_check.
    - Addition of on_the_fly_structure_saver().
    - Modification of structure_saver().

    This function was originally designed to accept a Li3InCl6-like structure. 
    One can provide different keywords. The most "Li3InCl6"-specific ones are insert_min_dist and insert_possibilities. These were determined by running VoronoiInterstitialGenerator at many distances and identifying which min_dist allowed to find how many charge_balance_specie sites. This was done on a 10 ions unit cell, that's why the code uses *len(stt)/10 to adapt when supercells (>10 ions) are provided. If changing the starting material/structure, one should recalculate these two lists, and provide another unit_cell_size.
    Note: These lists are only here to save the code the time of searching through a number of possible distances. VoronoiInterstitialGenerator() is called directly in the code to find the insertion sites.
    
    This class allows to generate, considering Li3InCl6 is A_3 M_1 X_6:
    - A_3 -> A_x 
    - M_1 -> M'_1 or M_{1-y} M'_y or M_{1-y-y'} M'_y M"_y'
    - X_6 -> X'_6 or X_{6-z} X'_z or X_{6-z-z'} X'_z X"_z'

    One should always consider that combinatorial substitution:
    1) often leads to equivalent structures (~90% of generated structures may be equivalent).
    2) scales as a /!\\ product of factorials /!\\. It is VERY advised to first to a dry run using combination_nb=True, that will only outputs the number of possibilities. 
    '''
    def __init__(
        self,
        substitution_dict,
        charge_balance_specie=None,
        file_name='no-name'+str(uuid.uuid4()),
        combination_nb=False,
        verbose=True,
        compress=True,
        insert_min_dist=[2.33,2.32,2.31,2.25,2.18],
        insert_possibilities=[2,6,10,12,14],
        unit_cell_size=10,
        check_unit_cell_size=False,
        size_of_list_before_write=1000,
    ):
        """
        Inputs:
            substitution_dict: dict in the form
            {"specie0": {"sp_to_replace": SpecieObject,
                        "replacers": {'name_of_replacer': {'charge': charge_of_replacer,
                                                           'fraction': fraction_to_replace},
                        },
            "specie1": {"sp_to_replace": SpecieObject,
                        "replacers": {'name_of_replacer': {'charge': charge_of_replacer,
                                                           'fraction': fraction_to_replace},
                        }}
            Note: 'charge' and 'fraction' are an int and a float.
        Args:
            charge_balance_specie: SpecieObject. Specie to remove or add to equilibrate charges. Default to None.
            filename: str. Name of file to store the structures. Default to 'no-name'+str(uuid.uuid4())
            combination_nb: bool. If True, then only predict the number of possibilites then return. Default to False.
            verbose: bool. Default to True.
            compress: bool. If True, gunzip the files. Default to True.
            insert_min_dist: list[float]. Particular distances (min_dist) provided to VoronoiInterstitialGenerator() to find interstitials.
            insert_possibilities: list[int]. Number of charge_balance_specie that can be inserted with respect to insert_min_dist value at the same index.
            unit_cell_size: int. Number of ions in the unit cell used to produce insert_min_dist and insert_possibilities. 
            check_unit_cell_size: bool. Default to False.
            size_of_list_before_write: int. Every size_of_list_before_write, the code appends the structures in memory to the file then resets the list. Default to 1000.
        """
        self.substitution_dict = substitution_dict
        self.charge_balance_specie = get_el_sp(charge_balance_specie)
        self.min_dist = False
        self.structure_file = file_name+'-structures.txt'
        if not combination_nb:
            with open(self.structure_file,'w') as fn_structures:
                # In case there are duplicatas
                fn_structures.write('Structures file initiated at '+datetime.now().strftime("%d/%m/%Y %H:%M:%S")+'\n')

        self.combination_nb = combination_nb
        self.verbose = verbose
        self.compress = compress
        self.insert_min_dist = insert_min_dist
        self.insert_possibilities = insert_possibilities
        self.unit_cell_size = unit_cell_size
        self.check_unit_cell_size = check_unit_cell_size
        self.size_of_list_before_write = size_of_list_before_write

    def apply_transformation(self, structure: Structure,
                             ):
        ## Check if provided unit_cell_size if the correct one
        if self.check_unit_cell_size:
            true_unit_cell_size = len(structure.copy().get_primitive_structure())
            if true_unit_cell_size != self.unit_cell_size:
                logger.info(f"Please check unit_cell_size, you provided {self.unit_cell_size}, while len(structure.copy().get_primitive_structure() gave {true_unit_cell_size}!. This was automatically corrected. If you don t want this correction, please turn off check_unit_cell_size by setting it to False.")
                self.unit_cell_size = true_unit_cell_size
        ## This function was adapted from the definition of charge(self) in /core/structure.py, line 397-400
        self.charge = 0
        for site in structure:
            for specie,amt in site.species.items():
                self.charge += (getattr(specie, "oxi_state", 0) or 0) * amt
        if self.charge !=0 and self.verbose:
            logger.info(f"Your system initial charge is: {self.charge}! This will be auto-corrected.")
        # Initialize a list to store the structures
        self.all_stts = []

        # Identify what the user expect the code to do
        if type(self.substitution_dict) != dict:
            raise ValueError(f'Please provide a dictionary. You provided a {type(self.substitution_dict)}')
        dict_keys = self.substitution_dict.keys()
        # Clean up the dictionary of unwanted keys.
        for key in dict_keys:
            if key not in ['specie0','specie1']:
                self.substitution_dict.pop(key, None)
        list_correct_keys = list(self.substitution_dict.keys())
        ## There is no correct key.
        if len(list_correct_keys) == 0:
            raise ValueError(f'Please use the keys "specie0" and "specie1". All other keys won t be read. You provided {dict_keys}.')
        ##### SINGLE SUBSTITUTION #####
        ## There is only one correct key: easy
        if len(list_correct_keys) == 1:
            correct_key = list_correct_keys[0]
            self.substitution_dict = self.substitution_dict[correct_key]
            try:
                dict_len = len(self.substitution_dict)
                self.sp_to_replace = self.substitution_dict['sp_to_replace']
                self.replacers = self.substitution_dict['replacers']
                replac_len = len(self.replacers)
            except (KeyError, TypeError):
                raise ValueError(f"The provided dictionary with key {correct_key} is not correct: {self.substitution_dict}")
            if replac_len == 1:
                logger.info("One_to_One")
                return self.One_to_One(structure)
            elif replac_len == 2:
                logger.info("One_to_Two")
                return self.One_to_Two(structure)
            elif replac_len == 3:
                if np.round(sum([self.replacers[name_of_replacer]['fraction'] for name_of_replacer in self.replacers.keys()]),12) == 1:
                    # As we are going to 100% remove the self.sp_to_replace, we replace it by the first entry of self.replacers
                    replacing_element = list(self.replacers.keys())[0]
                    replacer_sp = Specie(replacing_element,self.replacers[replacing_element]['charge'])
                    # The overall self.charge is updated inside the function below
                    structure = self.replace_base_element_in_structure(structure,sp_to_replace=self.sp_to_replace,replacer_sp=replacer_sp)
                    self.sp_to_replace = replacer_sp
                    self.replacers.pop(replacing_element)
                    logger.info("One_to_Two")
                    return self.One_to_Two(structure)
                else:
                    raise ValueError("not implemented yet!")
            else:
                raise ValueError("not implemented yet!")
        ##### DOUBLE SUBSTITUTION #####
        ## There are two correct keys: need to check if one is empty
        # Check if misinput: one dict is empty
        try:
            len_subs = [len(self.substitution_dict[correct_key]['replacers']) for correct_key in list_correct_keys]
        except (KeyError, TypeError):
            raise ValueError(f"The provided dictionary is incomplete: {self.substitution_dict}")

        if len_subs[0] > len_subs[1]:
            # If the first sub is bigger than the second, I reverse the lists to have (smaller,bigger)
            self.substitution_dict['specie0'],self.substitution_dict['specie1'] = self.substitution_dict['specie1'],self.substitution_dict['specie0']
            len_subs[0],len_subs[1] = len_subs[1],len_subs[0]

        if len_subs == [0,0]:
            raise ValueError(f"The provided dictionary with keys {list_correct_keys} is empty.")

        if 0 in len_subs:
        # this means one of the list is empty: it is a One_to_X substitution
            correct_key = 'specie1'
            self.substitution_dict = self.substitution_dict[correct_key]
            try:
                dict_len = len(self.substitution_dict)
                self.sp_to_replace = self.substitution_dict['sp_to_replace']
                self.replacers = self.substitution_dict['replacers']
                replac_len = len(self.replacers)
            except (KeyError, TypeError):
                raise ValueError(f"The provided dictionary with key {correct_key} is not correct: {self.substitution_dict}")
            if replac_len == 1:
                logger.info("One_to_One")
                return self.One_to_One(structure)
            elif replac_len == 2:
                logger.info("One_to_Two")
                return self.One_to_Two(structure)
            elif replac_len == 3:
                if np.round(sum([self.replacers[name_of_replacer]['fraction'] for name_of_replacer in self.replacers.keys()]),12) == 1:
                    # As we are going to 100% remove the self.sp_to_replace, we replace it by the first entry of self.replacers
                    replacing_element = list(self.replacers.keys())[0]
                    replacer_sp = Specie(replacing_element,self.replacers[replacing_element]['charge'])
                    # The overall self.charge is updated inside the function below
                    structure = self.replace_base_element_in_structure(structure,sp_to_replace=self.sp_to_replace,replacer_sp=replacer_sp)
                    self.sp_to_replace = replacer_sp
                    self.replacers.pop(replacing_element)
                    logger.info("One_to_Two")
                    return self.One_to_Two(structure)
                else:
                    raise ValueError("not implemented yet!")

        # Double substitution preparation
        if len_subs == [1,1]:
            logger.info("Two_to_OneOne")
            return self.Two_to_OneOne(structure)
        if len_subs == [1,2]:
            logger.info("Two_to_OneTwo")
            return self.Two_to_OneTwo(structure)
        if len_subs == [2,2]:
            return self.Two_to_TwoTwo(structure)
        if len_subs[1] == 3:
            replacers = self.substitution_dict['specie1']['replacers']
            if np.round(sum([replacers[name_of_replacer]['fraction']
                                for name_of_replacer in replacers.keys()]),12) == 1:
                # As we are going to 100% remove the sp_to_replace, we replace it by the first entry of replacers
                replacing_element = list(replacers.keys())[0]
                replacer_sp = Specie(replacing_element,replacers[replacing_element]['charge'])
                # The overall self.charge is updated inside the function below
                structure = self.replace_base_element_in_structure(structure,sp_to_replace=self.substitution_dict['specie1']['sp_to_replace'],replacer_sp=replacer_sp)
                self.substitution_dict['specie1']['sp_to_replace'] = replacer_sp
                self.substitution_dict['specie1']['replacers'].pop(replacing_element)
            else:
                raise ValueError("not implemented yet!")
            if len_subs[0] == 1:
                logger.info("Two_to_OneTwo")
                return self.Two_to_OneTwo(structure)
            if len_subs[0] == 2:
                logger.info("Two_to_TwoTwo")
                return self.Two_to_TwoTwo(structure)
            if len_subs[0] == 3:
                replacers = self.substitution_dict['specie0']['replacers']
                if np.round(sum([replacers[name_of_replacer]['fraction']
                                    for name_of_replacer in replacers.keys()]),12) == 1:
                    # As we are going to 100% remove the sp_to_replace, we replace it by the first entry of replacers
                    replacing_element = list(replacers.keys())[0]
                    replacer_sp = Specie(replacing_element,replacers[replacing_element]['charge'])
                    # The overall self.charge is updated inside the function below
                    structure = self.replace_base_element_in_structure(structure,sp_to_replace=self.substitution_dict['specie0']['sp_to_replace'],replacer_sp=replacer_sp)
                    self.substitution_dict['specie0']['sp_to_replace'] = replacer_sp
                    self.substitution_dict['specie0']['replacers'].pop(replacing_element)
                    logger.info("Two_to_TwoTwo")
                    return self.Two_to_TwoTwo(structure)
                else:
                    raise ValueError("not implemented yet!")
        # If nothing worked, we didn't implement it
        raise ValueError("not implemented yet!")




    ######################################################################################################################################
    ######################################################################################################################################
    def One_to_One(self, structure: Structure,
                             ):
        el = list(self.replacers.keys())[0]
        charge_el = self.replacers[el]['charge']
        self.insert_sp = Specie(el,charge_el)
        self.idx_sp_to_replace = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace]
        self.r_fraction = self.replacers[el]['fraction']
        self.replace_num = int(self.r_fraction*len(self.idx_sp_to_replace))
        # Copy the structure
        stt = structure.copy()
        ## CALCULATE TOTAL CHARGE considering fractions
        ## in order to know how many species to remove or append
        charge = self.charge + self.r_fraction * len(self.idx_sp_to_replace) *(
                                 charge_el - self.sp_to_replace.oxi_state)

        num_to_remove = round((charge / self.charge_balance_specie.oxi_state),14) if self.charge_balance_specie.oxi_state else 0.0
        ## Added by Pablo Roseiro Mar-27-2024: Safeguard if num_to_remove is not int()
        if abs(num_to_remove - round(num_to_remove)) > 1e-12:
            raise ValueError(f"Please correct your charge_balance_specie: {self.charge_balance_specie} \
                             as you need to add(+)/remove(-) {-round(num_to_remove,14)} atoms !")
        # Predict the number of structure prior to reduction
        if self.verbose or self.combination_nb:
            self.all_comb = comb(len(self.idx_sp_to_replace),
                                             self.replace_num)
        # NO NEED TO REMOVE OR ADD A SPECIE
        if num_to_remove == 0:
            return self.OtO_replace_specie(stt,
                                    )
        ## NEED TO ADD species
        elif num_to_remove < 0:
            return self.OtO_add_specie(stt,
                                    num_to_remove,
                                    )
        ## REMOVE species
        else:
            return self.OtO_remove_specie(stt,
                                    num_to_remove,
                                    )

    def OtO_replace_specie(self, stt,
                 ):
        # Use the combination tool of itertools to generate self.combinat nested loops
        # Loop over the number of species to add

        if self.verbose or self.combination_nb:
            logger.info('Total number of possible combinations: %s', self.all_comb)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return

        loop_sites_replace = combinations(self.idx_sp_to_replace,
                                         r=self.replace_num)

        # Loop over the replaceables
        for comb_rp in loop_sites_replace:
            stt_int = stt.copy()

            self.append_specie(stt_int,self.insert_sp,comb_rp)

            stt_int.remove_sites(comb_rp)
            # Append structures
            self.all_stts.append(stt_int)
            if len(self.all_stts) == self.size_of_list_before_write:
                self.on_the_fly_structure_saver()
                self.all_stts = []

        self.structure_saver()
        return

    def OtO_add_specie(self, stt,
                   num_to_remove,
                   ):
        # Try to find the lowest number of Li+ to insert as a function of min_dist
        for i in range(len(self.insert_possibilities)):
            if abs(round(num_to_remove)) <= self.insert_possibilities[i]*len(stt)/self.unit_cell_size:
                self.min_dist = self.insert_min_dist[i]
                break
        if not self.min_dist:
            logger.error(f"Error! Can't insert this amount of Li+: {abs(round(num_to_remove))}. Maximum is {self.insert_possibilities[-1]*len(stt)/self.unit_cell_size}.")
            return
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
        # Store the interstitial possibilities
        def_all_vig = []
        # Voronoi analysis of interstitials # Pablo Roseiro: /!\ it should be applied on structure.copy() not structure!
        vig = VoronoiInterstitialGenerator(min_dist=self.min_dist).generate(stt.copy(),insert_species=[self.charge_balance_specie._el._name_])
        # Extract the interstitials
        for defect_vig in vig:
            def_all_vig.append(defect_vig.equivalent_sites)
        # Flatten the list and only work with _frac_coords
        idx_sp_to_insert = [item._frac_coords for sublist in def_all_vig for item in sublist]
        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_insert = comb(len(list(range(len(idx_sp_to_insert)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_insert)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace = combinations(self.idx_sp_to_replace,
                                         r=self.replace_num)
        # Loop over the replaceables
        for comb_rp in loop_sites_replace:
            stt_int = stt.copy()

            self.append_specie(stt_int,self.insert_sp,comb_rp)
            stt_int.remove_sites(comb_rp)
            # Loop over the interstitial sites
            loop_sites_insert = combinations(list(range(len(idx_sp_to_insert))),
                                             r=combin) # Create self.combinat nested loops that do not repeat combinatorials


            for comb_insert in loop_sites_insert: # Loop over all combinations
                stt_int2 = stt_int.copy() # Intermediate structure
                self.insert_charge_balance_specie(stt_int2, self.charge_balance_specie, comb_insert,idx_sp_to_insert)
                # Append structures
                self.all_stts.append(stt_int2)
                if len(self.all_stts) == self.size_of_list_before_write:
                    self.on_the_fly_structure_saver()
                    self.all_stts = []

        self.structure_saver()
        return

    def OtO_remove_specie(self, stt,
                      num_to_remove,
                      ):
        # Flatten the list and only work with _frac_coords
        idx_sp_to_remove = [i for i in range(len(stt))
                             if stt[i].specie == self.charge_balance_specie]

        if abs(round(num_to_remove)) > len(idx_sp_to_remove):
            raise ValueError("There is not enough interstitial sites to remove: "+ \
                             f"need = {num_to_remove}, "+ \
                             f"you have = {len(idx_sp_to_remove)}.")

        ### Added by Pablo Roseiro: Apr-04-2024
        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_remove = comb(len(list(range(len(idx_sp_to_remove)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_remove)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        # Create self.combinat nested loops that do not repeat combinatorials
        loop_sites_replace = combinations(self.idx_sp_to_replace,
                                         r=self.replace_num)

        # Loop over the replaceables
        for comb_rp in loop_sites_replace:
            stt_int = stt.copy()
            self.append_specie(stt_int,self.insert_sp,comb_rp)

            stt_int.remove_sites(comb_rp)
            loop_sites_remove = combinations(list(range(len(idx_sp_to_remove))),
                                             r=combin)


            # Loop over the removable balance sites
            for comb_rmv in loop_sites_remove: # Loop over all combinations
                stt_int2 = stt_int.copy() # Intermediate structure
                stt_int2.remove_sites(comb_rmv)
                # Append structures
                self.all_stts.append(stt_int2)
                if len(self.all_stts) == self.size_of_list_before_write:
                    self.on_the_fly_structure_saver()
                    self.all_stts = []

        self.structure_saver()
        return
    ######################################################################################################################################
    def One_to_Two(self, structure: Structure,
                             ):
        el0, el1 = list(self.replacers.keys())
        charge_el0, charge_el1 = self.replacers[el0]['charge'], self.replacers[el1]['charge']
        self.insert_sp0 = Specie(el0,charge_el0)
        self.insert_sp1 = Specie(el1,charge_el1)
        self.idx_sp_to_replace = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace]
        self.r_fraction = [self.replacers[el0]['fraction'],self.replacers[el1]['fraction']]
        self.replace_num0 = int(self.r_fraction[0]*len(self.idx_sp_to_replace))
        self.replace_num1 = int(self.r_fraction[1]*len(self.idx_sp_to_replace))
        # Copy the structure
        stt = structure.copy()

        ## CALCULATE TOTAL CHARGE considering fractions
        ## in order to know how many species to remove or append
        charge = self.charge + \
                 self.r_fraction[0] * len(self.idx_sp_to_replace) *(
                                charge_el0 - self.sp_to_replace.oxi_state) + \
                 self.r_fraction[1] * len(self.idx_sp_to_replace) *(
                                charge_el1 - self.sp_to_replace.oxi_state)

        num_to_remove = round((charge / self.charge_balance_specie.oxi_state),14) if self.charge_balance_specie.oxi_state else 0.0
        ## Added by Pablo Roseiro Mar-27-2024: Safeguard if num_to_remove is not int()
        if abs(num_to_remove - round(num_to_remove)) > 1e-12:
            raise ValueError(f"Please correct your charge_balance_specie: {self.charge_balance_specie} \
                             as you need to add(+)/remove(-) {-round(num_to_remove,14)} atoms !")
        # Predict the number of structure prior to reduction
        if self.verbose or self.combination_nb:
            loop_sites_replace0 = comb(len(self.idx_sp_to_replace),
                                             self.replace_num0)
            loop_sites_replace1 = comb(len(self.idx_sp_to_replace)-self.replace_num0,
                                             self.replace_num1)
            self.all_comb = loop_sites_replace0*loop_sites_replace1
        # NO NEED TO REMOVE OR ADD A SPECIE
        if num_to_remove == 0:
            return self.OtT_replace_specie(stt,
                                    )
        ## NEED TO ADD species
        elif num_to_remove < 0:
            return self.OtT_add_specie(stt,
                                    num_to_remove,
                                    )
        ## REMOVE species
        else:
            return self.OtT_remove_specie(stt,
                                    num_to_remove,
                                    )

    def OtT_replace_specie(self, stt,
                 ):
        # Use the combination tool of itertools to generate self.combinat nested loops
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            logger.info('Total number of possible combinations: %s', self.all_comb)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace,
                                         r=self.replace_num0)

        # Loop over the replaceables
        for comb_rp0 in loop_sites_replace0:
            # Idea (26Nov2024): use numpy array like: np.array(self.idx_sp_to_replace)[np.where(np.array(self.idx_sp_to_replace) != np.array(comb_rp0))] ??
            loop_sites_replace1 = combinations([idx for idx in self.idx_sp_to_replace if idx not in comb_rp0],
                                             r=self.replace_num1)

            for comb_rp1 in loop_sites_replace1:
                stt_int = stt.copy()
                self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                self.append_specie(stt_int,self.insert_sp1,comb_rp1)

                stt_int.remove_sites(comb_rp0+comb_rp1)

                self.all_stts.append(stt_int)
                if len(self.all_stts) == self.size_of_list_before_write:
                    self.on_the_fly_structure_saver()
                    self.all_stts = []

        self.structure_saver()
        return

    def OtT_add_specie(self, stt,
                   num_to_remove,
                   ):
        # Try to find the lowest number of Li+ to insert as a function of min_dist
        for i in range(len(self.insert_possibilities)):
            if abs(round(num_to_remove)) <= self.insert_possibilities[i]*len(stt)/self.unit_cell_size:
                self.min_dist = self.insert_min_dist[i]
                break
        if not self.min_dist:
            logger.error(f"Error! Can't insert this amount of Li+: {abs(round(num_to_remove))}. Maximum is {self.insert_possibilities[-1]*len(stt)/self.unit_cell_size}.")
            return
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
        # Store the interstitial possibilities
        def_all_vig = []
        # Voronoi analysis of interstitials # Pablo Roseiro: /!\ it should be applied on structure.copy() not structure!
        vig = VoronoiInterstitialGenerator(min_dist=self.min_dist).generate(stt.copy(),insert_species=[self.charge_balance_specie._el._name_])
        # Extract the interstitials
        for defect_vig in vig:
            def_all_vig.append(defect_vig.equivalent_sites)
        # Flatten the list and only work with _frac_coords
        idx_sp_to_insert = [item._frac_coords for sublist in def_all_vig for item in sublist]

        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_insert = comb(len(list(range(len(idx_sp_to_insert)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_insert)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace,
                                         r=self.replace_num0)
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1 = combinations([idx for idx in self.idx_sp_to_replace if idx not in comb_rp0],
                                             r=self.replace_num1)
            for comb_rp1 in loop_sites_replace1:
                stt_int = stt.copy()
                self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                self.append_specie(stt_int,self.insert_sp1,comb_rp1)

                stt_int.remove_sites(comb_rp0+comb_rp1)
                # Loop over the interstitial sites
                loop_sites_insert = combinations(list(range(len(idx_sp_to_insert))),
                                                 r=combin) # Create self.combinat nested loops that do not repeat combinatorials

                for comb_insert in loop_sites_insert: # Loop over all combinations
                    stt_int2 = stt_int.copy() # Intermediate structure
                    self.insert_charge_balance_specie(stt_int2,self.charge_balance_specie,comb_insert,idx_sp_to_insert)

                    self.all_stts.append(stt_int2)
                    if len(self.all_stts) == self.size_of_list_before_write:
                        self.on_the_fly_structure_saver()
                        self.all_stts = []

        self.structure_saver()
        return

    def OtT_remove_specie(self, stt,
                      num_to_remove,
                      ):
        # Flatten the list and only work with _frac_coords
        idx_sp_to_remove = [i for i in range(len(stt))
                             if stt[i].specie == self.charge_balance_specie]

        if abs(round(num_to_remove)) > len(idx_sp_to_remove):
            raise ValueError("There is not enough interstitial sites to remove: "+ \
                             f"need = {num_to_remove}, "+ \
                             f"you have = {len(idx_sp_to_remove)}.")

        ### Added by Pablo Roseiro: Apr-04-2024
        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_remove = comb(len(list(range(len(idx_sp_to_remove)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_remove)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace,
                                         r=self.replace_num0)
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1 = combinations([idx for idx in self.idx_sp_to_replace if idx not in comb_rp0],
                                             r=self.replace_num1)
            for comb_rp1 in loop_sites_replace1:
                stt_int = stt.copy()

                self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                self.append_specie(stt_int,self.insert_sp1,comb_rp1)

                stt_int.remove_sites(comb_rp0+comb_rp1)
                loop_sites_remove = combinations(list(range(len(idx_sp_to_remove))),
                                                 r=combin)


                # Loop over the removable balance sites
                for comb_rmv in loop_sites_remove: # Loop over all combinations
                    stt_int2 = stt_int.copy() # Intermediate structure
                    stt_int2.remove_sites(comb_rmv)
                    # Append structures
                    self.all_stts.append(stt_int2)
                    if len(self.all_stts) == self.size_of_list_before_write:
                        self.on_the_fly_structure_saver()
                        self.all_stts = []

        self.structure_saver()

        return
    ######################################################################################################################################
    def Two_to_OneOne(self, structure: Structure,
                             ):
        replacers0 = self.substitution_dict['specie0']['replacers']
        replacers1 = self.substitution_dict['specie1']['replacers']
        el0 = list(replacers0.keys())[0]
        el1 = list(replacers1.keys())[0]
        charge_el0 = replacers0[el0]['charge']
        charge_el1 = replacers1[el1]['charge']

        self.insert_sp0 = Specie(el0,charge_el0)
        self.insert_sp1 = Specie(el1,charge_el1)

        self.sp_to_replace = [self.substitution_dict['specie0']['sp_to_replace'],self.substitution_dict['specie1']['sp_to_replace']]

        self.idx_sp_to_replace0 = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace[0]]
        self.idx_sp_to_replace1 = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace[1]]

        self.r_fraction = [replacers0[el0]['fraction'],
                           replacers1[el1]['fraction']]
        self.replace_num0 = int(self.r_fraction[0]*len(self.idx_sp_to_replace0))
        self.replace_num1 = int(self.r_fraction[1]*len(self.idx_sp_to_replace1))
        # Copy the structure
        stt = structure.copy()

        ## CALCULATE TOTAL CHARGE after fractional replacement
        ## in order to know how many species to remove or append
        charge = self.charge + \
                 self.r_fraction[0] * len(self.idx_sp_to_replace0) *(
                                 charge_el0 - self.sp_to_replace[0].oxi_state) + \
                 self.r_fraction[1] * len(self.idx_sp_to_replace1) *(
                                         charge_el1 - self.sp_to_replace[1].oxi_state)

        num_to_remove = round((charge / self.charge_balance_specie.oxi_state),14) if self.charge_balance_specie.oxi_state else 0.0
        ## Added by Pablo Roseiro Mar-27-2024: Safeguard if num_to_remove is not int()
        if abs(num_to_remove - round(num_to_remove)) > 1e-12:
            raise ValueError(f"Please correct your charge_balance_specie: {self.charge_balance_specie} \
                             as you need to add(+)/remove(-) {-round(num_to_remove,14)} atoms !")
        # Predict the number of structure prior to reduction
        if self.verbose or self.combination_nb:
            loop_sites_replace0 = comb(len(self.idx_sp_to_replace0),
                                             self.replace_num0)
            loop_sites_replace1 = comb(len(self.idx_sp_to_replace1),
                                             self.replace_num1)
            self.all_comb = loop_sites_replace0*loop_sites_replace1
        # NO NEED TO REMOVE OR ADD A SPECIE
        if num_to_remove == 0:
            return self.TtOO_replace_specie(stt,
                                 )
        ## NEED TO ADD species
        elif num_to_remove < 0:
            return self.TtOO_add_specie(stt,
                                 num_to_remove,
                                 )
        ## REMOVE species
        else:
            return self.TtOO_remove_specie(stt,
                                 num_to_remove,
                                 )

    def TtOO_replace_specie(self, stt,
                 ):
        # Use the combination tool of itertools to generate self.combinat nested loops
        # Loop over the number of species to add

        if self.verbose or self.combination_nb:
            logger.info('Total number of possible combinations: %s', self.all_comb)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0)

        # Loop over the replaceables
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1 = combinations(self.idx_sp_to_replace1,
                                             r=self.replace_num1)
            for comb_rp1 in loop_sites_replace1:
                stt_int = stt.copy()
                self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                self.append_specie(stt_int,self.insert_sp1,comb_rp1)

                stt_int.remove_sites(comb_rp0+comb_rp1)

                # Append structures
                self.all_stts.append(stt_int)
                if len(self.all_stts) == self.size_of_list_before_write:
                    self.on_the_fly_structure_saver()
                    self.all_stts = []

        self.structure_saver()
        return

    def TtOO_add_specie(self, stt,
                   num_to_remove,
                   ):
        # Try to find the lowest number of Li+ to insert as a function of min_dist
        for i in range(len(self.insert_possibilities)):
            if abs(round(num_to_remove)) <= self.insert_possibilities[i]*len(stt)/self.unit_cell_size:
                self.min_dist = self.insert_min_dist[i]
                break
        if not self.min_dist:
            logger.error(f"Error! Can't insert this amount of Li+: {abs(round(num_to_remove))}. Maximum is {self.insert_possibilities[-1]*len(stt)/self.unit_cell_size}.")
            return
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
        # Store the interstitial possibilities
        def_all_vig = []
        # Voronoi analysis of interstitials # Pablo Roseiro: /!\ it should be applied on structure.copy() not structure!
        vig = VoronoiInterstitialGenerator(min_dist=self.min_dist).generate(stt.copy(),insert_species=[self.charge_balance_specie._el._name_])
        # Extract the interstitials
        for defect_vig in vig:
            def_all_vig.append(defect_vig.equivalent_sites)
        # Flatten the list and only work with _frac_coords
        idx_sp_to_insert = [item._frac_coords for sublist in def_all_vig for item in sublist]

        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_insert = comb(len(idx_sp_to_insert),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_insert)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0)
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1 = combinations(self.idx_sp_to_replace1,
                                             r=self.replace_num1)
            for comb_rp1 in loop_sites_replace1:
                stt_int = stt.copy()

                self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                self.append_specie(stt_int,self.insert_sp1,comb_rp1)

                stt_int.remove_sites(comb_rp0+comb_rp1)
                # Loop over the interstitial sites
                loop_sites_insert = combinations(list(range(len(idx_sp_to_insert))),
                                                 r=combin) # Create self.combinat nested loops that do not repeat combinatorials


                for comb_insert in loop_sites_insert: # Loop over all combinations
                    stt_int2 = stt_int.copy() # Intermediate structure
                    self.insert_charge_balance_specie(stt_int2,self.charge_balance_specie,comb_insert,idx_sp_to_insert)

                    # Append structures
                    self.all_stts.append(stt_int2)
                    if len(self.all_stts) == self.size_of_list_before_write:
                        self.on_the_fly_structure_saver()
                        self.all_stts = []

        self.structure_saver()
        return

    def TtOO_remove_specie(self, stt,
                      num_to_remove,
                      ):
        # Flatten the list and only work with _frac_coords
        idx_sp_to_remove = [i for i in range(len(stt))
                             if stt[i].specie == self.charge_balance_specie]

        if abs(round(num_to_remove)) > len(idx_sp_to_remove):
            raise ValueError("There is not enough interstitial sites to remove: "+ \
                             f"need = {num_to_remove}, "+ \
                             f"you have = {len(idx_sp_to_remove)}.")

        ### Added by Pablo Roseiro: Apr-04-2024
        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_remove = comb(len(list(range(len(idx_sp_to_remove)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_remove)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0)
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1 = combinations(self.idx_sp_to_replace1,
                                             r=self.replace_num1)
            for comb_rp1 in loop_sites_replace1:
                stt_int = stt.copy()

                self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                self.append_specie(stt_int,self.insert_sp1,comb_rp1)

                stt_int.remove_sites(comb_rp0+comb_rp1)
                loop_sites_remove = combinations(list(range(len(idx_sp_to_remove))),
                                                 r=combin)


                # Loop over the removable balance sites
                for comb_rmv in loop_sites_remove: # Loop over all combinations
                    stt_int2 = stt_int.copy() # Intermediate structure
                    stt_int2.remove_sites(comb_rmv)
                    # Append structures
                    self.all_stts.append(stt_int2)
                    if len(self.all_stts) == self.size_of_list_before_write:
                        self.on_the_fly_structure_saver()
                        self.all_stts = []

        self.structure_saver()

        return
        ######################################################################################################################################
    ######################################################################################################################################
    def Two_to_OneTwo(self, structure: Structure,
                             ):
        replacers0 = self.substitution_dict['specie0']['replacers']
        replacers1 = self.substitution_dict['specie1']['replacers']
        # First sub is always 1el long
        el0 = list(replacers0.keys())[0]
        charge_el0 = replacers0[el0]['charge']

        # Second sub is always 2el long
        el1a, el1b = list(replacers1.keys())
        charge_el1a = replacers1[el1a]['charge']
        charge_el1b = replacers1[el1b]['charge']

        self.insert_sp0 = Specie(el0,charge_el0)
        self.insert_sp1a = Specie(el1a,charge_el1a)
        self.insert_sp1b = Specie(el1b,charge_el1b)

        self.sp_to_replace = [self.substitution_dict['specie0']['sp_to_replace'],self.substitution_dict['specie1']['sp_to_replace']]

        self.idx_sp_to_replace0 = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace[0]]
        self.idx_sp_to_replace1 = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace[1]]



        self.r_fraction = [replacers0[el0]['fraction'],
                           [replacers1[el1a]['fraction'],
                            replacers1[el1b]['fraction']]]

        self.replace_num0 = int(self.r_fraction[0]*len(self.idx_sp_to_replace0))
        self.replace_num1a = int(self.r_fraction[1][0]*len(self.idx_sp_to_replace1))
        self.replace_num1b = int(self.r_fraction[1][1]*len(self.idx_sp_to_replace1))
        # Copy the structure
        stt = structure.copy()
        ## CALCULATE TOTAL CHARGE after fractional replacement
        ## in order to know how many species to remove or append
        charge = self.charge + \
                 self.r_fraction[0] * len(self.idx_sp_to_replace0) *(
                                 charge_el0 - self.sp_to_replace[0].oxi_state) + \
                 self.r_fraction[1][0] * len(self.idx_sp_to_replace1) *(
                                         charge_el1a - self.sp_to_replace[1].oxi_state) +\
                 self.r_fraction[1][1] * len(self.idx_sp_to_replace1) *(
                                         charge_el1b - self.sp_to_replace[1].oxi_state)

        num_to_remove = round((charge / self.charge_balance_specie.oxi_state),14) if self.charge_balance_specie.oxi_state else 0.0
        ## Added by Pablo Roseiro Mar-27-2024: Safeguard if num_to_remove is not int()
        if abs(num_to_remove - round(num_to_remove)) > 1e-12:
            raise ValueError(f"Please correct your charge_balance_specie: {self.charge_balance_specie} \
                             as you need to add(+)/remove(-) {-round(num_to_remove,14)} atoms !")
        # Predict the number of structure prior to reduction
        if self.verbose or self.combination_nb:
            loop_sites_replace0 = comb(len(self.idx_sp_to_replace0),
                                             self.replace_num0)
            loop_sites_replace1a = comb(len(self.idx_sp_to_replace1),
                                             self.replace_num1a)
            loop_sites_replace1b = comb(len(self.idx_sp_to_replace1)-self.replace_num1a,
                                             self.replace_num1b)
            self.all_comb = loop_sites_replace0*loop_sites_replace1a*loop_sites_replace1b
        # NO NEED TO REMOVE OR ADD A SPECIE
        if num_to_remove == 0:
            return self.TtOT_replace_specie(stt,
                                 )
        ## NEED TO ADD species
        elif num_to_remove < 0:
            return self.TtOT_add_specie(stt,
                                 num_to_remove,
                                 )
        ## REMOVE species
        else:
            return self.TtOT_remove_specie(stt,
                                 num_to_remove,
                                 )

    def TtOT_replace_specie(self, stt,
                 ):
        # Use the combination tool of itertools to generate self.combinat nested loops
        # Loop over the number of species to add

        if self.verbose or self.combination_nb:
            logger.info('Total number of possible combinations: %s', self.all_comb)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0)

        # Loop over the replaceables
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1a = combinations(self.idx_sp_to_replace1,
                                             r=self.replace_num1a)
            for comb_rp1a in loop_sites_replace1a:
                loop_sites_replace1b = combinations([idx for idx in self.idx_sp_to_replace1 if idx not in comb_rp1a],
                                             r=self.replace_num1b)
                for comb_rp1b in loop_sites_replace1b:
                    stt_int = stt.copy()
                    self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                    self.append_specie(stt_int,self.insert_sp1a,comb_rp1a)
                    self.append_specie(stt_int,self.insert_sp1b,comb_rp1b)

                    stt_int.remove_sites(comb_rp0+comb_rp1a+comb_rp1b)

                    # Append structures
                    self.all_stts.append(stt_int)
                    if len(self.all_stts) == self.size_of_list_before_write:
                        self.on_the_fly_structure_saver()
                        self.all_stts = []

        self.structure_saver()
        return

    def TtOT_add_specie(self, stt,
                   num_to_remove,
                   ):
        # Try to find the lowest number of Li+ to insert as a function of min_dist
        for i in range(len(self.insert_possibilities)):
            if abs(round(num_to_remove)) <= self.insert_possibilities[i]*len(stt)/self.unit_cell_size:
                self.min_dist = self.insert_min_dist[i]
                break
        if not self.min_dist:
            logger.error(f"Error! Can't insert this amount of Li+: {abs(round(num_to_remove))}. Maximum is {self.insert_possibilities[-1]*len(stt)/self.unit_cell_size}.")
            return
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
        # Store the interstitial possibilities
        def_all_vig = []
        # Voronoi analysis of interstitials # Pablo Roseiro: /!\ it should be applied on structure.copy() not structure!
        vig = VoronoiInterstitialGenerator(min_dist=self.min_dist).generate(stt.copy(),insert_species=[self.charge_balance_specie._el._name_])
        # Extract the interstitials
        for defect_vig in vig:
            def_all_vig.append(defect_vig.equivalent_sites)
        # Flatten the list and only work with _frac_coords
        idx_sp_to_insert = [item._frac_coords for sublist in def_all_vig for item in sublist]

        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_insert = comb(len(idx_sp_to_insert),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_insert)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0)
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1a = combinations(self.idx_sp_to_replace1,
                                             r=self.replace_num1a)
            for comb_rp1a in loop_sites_replace1a:
                loop_sites_replace1b = combinations([idx for idx in self.idx_sp_to_replace1 if idx not in comb_rp1a],
                                             r=self.replace_num1b)
                for comb_rp1b in loop_sites_replace1b:
                    stt_int = stt.copy()

                    self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                    self.append_specie(stt_int,self.insert_sp1a,comb_rp1a)
                    self.append_specie(stt_int,self.insert_sp1b,comb_rp1b)

                    stt_int.remove_sites(comb_rp0+comb_rp1a+comb_rp1b)
                    # Loop over the interstitial sites
                    loop_sites_insert = combinations(list(range(len(idx_sp_to_insert))),
                                                    r=combin) # Create self.combinat nested loops that do not repeat combinatorials


                    for comb_insert in loop_sites_insert: # Loop over all combinations
                        stt_int2 = stt_int.copy() # Intermediate structure
                        self.insert_charge_balance_specie(stt_int2,self.charge_balance_specie,comb_insert,idx_sp_to_insert)

                        # Append structures
                        self.all_stts.append(stt_int2)
                        if len(self.all_stts) == self.size_of_list_before_write:
                            self.on_the_fly_structure_saver()
                            self.all_stts = []

        self.structure_saver()
        return

    def TtOT_remove_specie(self, stt,
                      num_to_remove,
                      ):
        # Flatten the list and only work with _frac_coords
        idx_sp_to_remove = [i for i in range(len(stt))
                             if stt[i].specie == self.charge_balance_specie]

        if abs(round(num_to_remove)) > len(idx_sp_to_remove):
            raise ValueError("There is not enough interstitial sites to remove: "+ \
                             f"need = {num_to_remove}, "+ \
                             f"you have = {len(idx_sp_to_remove)}.")

        ### Added by Pablo Roseiro: Apr-04-2024
        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_remove = comb(len(list(range(len(idx_sp_to_remove)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_remove)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0 = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0)
        for comb_rp0 in loop_sites_replace0:
            loop_sites_replace1a = combinations(self.idx_sp_to_replace1,
                                             r=self.replace_num1a)
            for comb_rp1a in loop_sites_replace1a:
                loop_sites_replace1b = combinations([idx for idx in self.idx_sp_to_replace1 if idx not in comb_rp1a],
                                             r=self.replace_num1b)
                for comb_rp1b in loop_sites_replace1b:
                    stt_int = stt.copy()

                    self.append_specie(stt_int,self.insert_sp0,comb_rp0)
                    self.append_specie(stt_int,self.insert_sp1a,comb_rp1a)
                    self.append_specie(stt_int,self.insert_sp1b,comb_rp1b)

                    stt_int.remove_sites(comb_rp0+comb_rp1a+comb_rp1b)
                    loop_sites_remove = combinations(list(range(len(idx_sp_to_remove))),
                                                    r=combin)


                    # Loop over the removable balance sites
                    for comb_rmv in loop_sites_remove: # Loop over all combinations
                        stt_int2 = stt_int.copy() # Intermediate structure
                        stt_int2.remove_sites(comb_rmv)
                        # Append structures
                        self.all_stts.append(stt_int2)
                        if len(self.all_stts) == self.size_of_list_before_write:
                            self.on_the_fly_structure_saver()
                            self.all_stts = []

        self.structure_saver()

        return
        ######################################################################################################################################
    ######################################################################################################################################
    def Two_to_TwoTwo(self, structure: Structure,
                             ):
        replacers0 = self.substitution_dict['specie0']['replacers']
        replacers1 = self.substitution_dict['specie1']['replacers']
        # First sub is always 2el long
        el0a, el0b = list(replacers0.keys())
        charge_el0a = replacers0[el0a]['charge']
        charge_el0b = replacers0[el0b]['charge']

        # Second sub is always 2el long
        el1a, el1b = list(replacers1.keys())
        charge_el1a = replacers1[el1a]['charge']
        charge_el1b = replacers1[el1b]['charge']

        self.insert_sp0a = Specie(el0a,charge_el0a)
        self.insert_sp0b = Specie(el0b,charge_el0b)
        self.insert_sp1a = Specie(el1a,charge_el1a)
        self.insert_sp1b = Specie(el1b,charge_el1b)

        self.sp_to_replace = [self.substitution_dict['specie0']['sp_to_replace'],self.substitution_dict['specie1']['sp_to_replace']]

        self.idx_sp_to_replace0 = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace[0]]
        self.idx_sp_to_replace1 = [i for i in range(len(structure))
                             if structure[i].specie == self.sp_to_replace[1]]

        self.r_fraction = [[replacers0[el0a]['fraction'],
                            replacers0[el0b]['fraction']],
                           [replacers1[el1a]['fraction'],
                            replacers1[el1b]['fraction']]]

        self.replace_num0a = int(self.r_fraction[0][0]*len(self.idx_sp_to_replace0))
        self.replace_num0b = int(self.r_fraction[0][1]*len(self.idx_sp_to_replace0))
        self.replace_num1a = int(self.r_fraction[1][0]*len(self.idx_sp_to_replace1))
        self.replace_num1b = int(self.r_fraction[1][1]*len(self.idx_sp_to_replace1))
        # Copy the structure
        stt = structure.copy()

        ## CALCULATE TOTAL CHARGE after fractional replacement
        ## in order to know how many species to remove or append
        charge = self.charge + \
                 self.r_fraction[0][0] * len(self.idx_sp_to_replace0) *(
                                 charge_el0a - self.sp_to_replace[0].oxi_state) + \
                 self.r_fraction[0][1] * len(self.idx_sp_to_replace0) *(
                                 charge_el0b - self.sp_to_replace[0].oxi_state) + \
                 self.r_fraction[1][0] * len(self.idx_sp_to_replace1) *(
                                         charge_el1a - self.sp_to_replace[1].oxi_state) +\
                 self.r_fraction[1][1] * len(self.idx_sp_to_replace1) *(
                                         charge_el1b - self.sp_to_replace[1].oxi_state)

        num_to_remove = round((charge / self.charge_balance_specie.oxi_state),14) if self.charge_balance_specie.oxi_state else 0.0
        ## Added by Pablo Roseiro Mar-27-2024: Safeguard if num_to_remove is not int()
        if abs(num_to_remove - round(num_to_remove)) > 1e-12:
            raise ValueError(f"Please correct your charge_balance_specie: {self.charge_balance_specie} \
                             as you need to add(+)/remove(-) {-round(num_to_remove,14)} atoms !")
        # Predict the number of structure prior to reduction
        if self.verbose or self.combination_nb:
            loop_sites_replace0a = comb(len(self.idx_sp_to_replace0),
                                             self.replace_num0a)
            loop_sites_replace0b = comb(len(self.idx_sp_to_replace0)-self.replace_num0a,
                                             self.replace_num0b)
            loop_sites_replace1a = comb(len(self.idx_sp_to_replace1),
                                             self.replace_num1a)
            loop_sites_replace1b = comb(len(self.idx_sp_to_replace1)-self.replace_num1a,
                                             self.replace_num1b)
            self.all_comb = loop_sites_replace0a*loop_sites_replace0b*loop_sites_replace1a*loop_sites_replace1b

        # NO NEED TO REMOVE OR ADD A SPECIE
        if num_to_remove == 0:
            return self.TtTT_replace_specie(stt,
                                 )
        ## NEED TO ADD species
        elif num_to_remove < 0:
            return self.TtTT_add_specie(stt,
                                 num_to_remove,
                                 )
        ## REMOVE species
        else:
            return self.TtTT_remove_specie(stt,
                                 num_to_remove,
                                 )

    def TtTT_replace_specie(self, stt,
                 ):
        # Use the combination tool of itertools to generate self.combinat nested loops
        # Loop over the number of species to add

        if self.verbose or self.combination_nb:
            logger.info('Total number of possible combinations: %s', self.all_comb)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0a = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0a)

        # Loop over the replaceables
        for comb_rp0a in loop_sites_replace0a:
            loop_sites_replace0b = combinations([idx for idx in self.idx_sp_to_replace0 if idx not in comb_rp0a],
                                         r=self.replace_num0b)
            for comb_rp0b in loop_sites_replace0b:
                loop_sites_replace1a = combinations(self.idx_sp_to_replace1,
                                                r=self.replace_num1a)
                for comb_rp1a in loop_sites_replace1a:
                    loop_sites_replace1b = combinations([idx for idx in self.idx_sp_to_replace1 if idx not in comb_rp1a],
                                                r=self.replace_num1b)
                    for comb_rp1b in loop_sites_replace1b:
                        stt_int = stt.copy()
                        self.append_specie(stt_int,self.insert_sp0a,comb_rp0a)
                        self.append_specie(stt_int,self.insert_sp0b,comb_rp0b)
                        self.append_specie(stt_int,self.insert_sp1a,comb_rp1a)
                        self.append_specie(stt_int,self.insert_sp1b,comb_rp1b)

                        stt_int.remove_sites(comb_rp0a+comb_rp0b+comb_rp1a+comb_rp1b)

                        # Append structures
                        self.all_stts.append(stt_int)
                        if len(self.all_stts) == self.size_of_list_before_write:
                            self.on_the_fly_structure_saver()
                            self.all_stts = []

        self.structure_saver()
        return

    def TtTT_add_specie(self, stt,
                   num_to_remove,
                   ):
        # Try to find the lowest number of Li+ to insert as a function of min_dist
        for i in range(len(self.insert_possibilities)):
            if abs(round(num_to_remove)) <= self.insert_possibilities[i]*len(stt)/self.unit_cell_size:
                self.min_dist = self.insert_min_dist[i]
                break
        if not self.min_dist:
            logger.error(f"Error! Can't insert this amount of Li+: {abs(round(num_to_remove))}. Maximum is {self.insert_possibilities[-1]*len(stt)/self.unit_cell_size}.")
            return
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
        # Store the interstitial possibilities
        def_all_vig = []
        # Voronoi analysis of interstitials # Pablo Roseiro: /!\ it should be applied on structure.copy() not structure!
        vig = VoronoiInterstitialGenerator(min_dist=self.min_dist).generate(stt.copy(),insert_species=[self.charge_balance_specie._el._name_])
        # Extract the interstitials
        for defect_vig in vig:
            def_all_vig.append(defect_vig.equivalent_sites)
        # Flatten the list and only work with _frac_coords
        idx_sp_to_insert = [item._frac_coords for sublist in def_all_vig for item in sublist]

        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_insert = comb(len(idx_sp_to_insert),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_insert)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0a = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0a)
        for comb_rp0a in loop_sites_replace0a:
            loop_sites_replace0b = combinations([idx for idx in self.idx_sp_to_replace0 if idx not in comb_rp0a],
                                         r=self.replace_num0b)
            for comb_rp0b in loop_sites_replace0b:
                loop_sites_replace1a = combinations(self.idx_sp_to_replace1,
                                                r=self.replace_num1a)
                for comb_rp1a in loop_sites_replace1a:
                    loop_sites_replace1b = combinations([idx for idx in self.idx_sp_to_replace1 if idx not in comb_rp1a],
                                                r=self.replace_num1b)
                    for comb_rp1b in loop_sites_replace1b:
                        stt_int = stt.copy()

                        self.append_specie(stt_int,self.insert_sp0a,comb_rp0a)
                        self.append_specie(stt_int,self.insert_sp0b,comb_rp0b)
                        self.append_specie(stt_int,self.insert_sp1a,comb_rp1a)
                        self.append_specie(stt_int,self.insert_sp1b,comb_rp1b)

                        stt_int.remove_sites(comb_rp0a+comb_rp0b+comb_rp1a+comb_rp1b)
                        # Loop over the interstitial sites
                        loop_sites_insert = combinations(list(range(len(idx_sp_to_insert))),
                                                        r=combin) # Create self.combinat nested loops that do not repeat combinatorials


                        for comb_insert in loop_sites_insert: # Loop over all combinations
                            stt_int2 = stt_int.copy() # Intermediate structure
                            self.insert_charge_balance_specie(stt_int2,self.charge_balance_specie,comb_insert,idx_sp_to_insert)

                            # Append structures
                            self.all_stts.append(stt_int2)
                            if len(self.all_stts) == self.size_of_list_before_write:
                                self.on_the_fly_structure_saver()
                                self.all_stts = []

        self.structure_saver()
        return

    def TtTT_remove_specie(self, stt,
                      num_to_remove,
                      ):
        # Flatten the list and only work with _frac_coords
        idx_sp_to_remove = [i for i in range(len(stt))
                             if stt[i].specie == self.charge_balance_specie]

        if abs(round(num_to_remove)) > len(idx_sp_to_remove):
            raise ValueError("There is not enough interstitial sites to remove: "+ \
                             f"need = {num_to_remove}, "+ \
                             f"you have = {len(idx_sp_to_remove)}.")

        ### Added by Pablo Roseiro: Apr-04-2024
        # Use the combination tool of itertools to generate self.combinat nested loops
        combin = int(abs(num_to_remove))
        # Loop over the number of species to add
        if self.verbose or self.combination_nb:
            loop_sites_remove = comb(len(list(range(len(idx_sp_to_remove)))),
                                             combin)
            logger.info('Total number of possible combinations: %s', self.all_comb*loop_sites_remove)
            if self.combination_nb:
                logger.info("Nothing else was produced.")
                return
        loop_sites_replace0a = combinations(self.idx_sp_to_replace0,
                                         r=self.replace_num0a)
        for comb_rp0a in loop_sites_replace0a:
            loop_sites_replace0b = combinations([idx for idx in self.idx_sp_to_replace0 if idx not in comb_rp0a],
                                         r=self.replace_num0b)
            for comb_rp0b in loop_sites_replace0b:
                loop_sites_replace1a = combinations(self.idx_sp_to_replace1,
                                                r=self.replace_num1a)
                for comb_rp1a in loop_sites_replace1a:
                    loop_sites_replace1b = combinations([idx for idx in self.idx_sp_to_replace1 if idx not in comb_rp1a],
                                                r=self.replace_num1b)
                    for comb_rp1b in loop_sites_replace1b:
                        stt_int = stt.copy()
                        self.append_specie(stt_int,self.insert_sp0a,comb_rp0a)
                        self.append_specie(stt_int,self.insert_sp0b,comb_rp0b)
                        self.append_specie(stt_int,self.insert_sp1a,comb_rp1a)
                        self.append_specie(stt_int,self.insert_sp1b,comb_rp1b)

                        stt_int.remove_sites(comb_rp0a+comb_rp0b+comb_rp1a+comb_rp1b)
                        loop_sites_remove = combinations(list(range(len(idx_sp_to_remove))),
                                                        r=combin)

                        # Loop over the removable balance sites
                        for comb_rmv in loop_sites_remove: # Loop over all combinations
                            stt_int2 = stt_int.copy() # Intermediate structure
                            stt_int2.remove_sites(comb_rmv)
                            # Append structures
                            self.all_stts.append(stt_int2)
                            if len(self.all_stts) == self.size_of_list_before_write:
                                self.on_the_fly_structure_saver()
                                self.all_stts = []

        self.structure_saver()

        return
    ######################################################################################################################################
    def replace_base_element_in_structure(self,structure,sp_to_replace,replacer_sp):
        stt = structure.copy().replace_species({sp_to_replace:replacer_sp})
        self.charge = 0
        for site in stt:
            for specie,amt in site.species.items():
                self.charge += (getattr(specie, "oxi_state", 0) or 0) * amt
        return stt
    ######################################################################################################################################
    def structure_saver(self):
        with open(self.structure_file, 'a') as fn_structures:
             # Date the end times
            fn_structures.write('Structures file terminated at '+datetime.now().strftime("%d/%m/%Y %H:%M:%S")+'\n')
        if self.compress:
            import gzip
            import shutil

            # Specify the input and output file paths
            input_file = self.structure_file  # Original text file
            output_file = self.structure_file+'.gz'  # Compressed file

            # Compress the text file
            with open(input_file, 'rb') as f_in:
                with gzip.open(output_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            import os
            os.remove(input_file)
            logger.info(f'File {input_file} has been compressed to {output_file}, then deleted.')
        return
    def on_the_fly_structure_saver(self):
        with open(self.structure_file, 'a') as fn_structures:
            nb_stts = len(self.all_stts)
            for stt in self.all_stts:
                fn_structures.write(stt.to(fmt='poscar'))
        return
    ######################################################################################################################################
    def append_specie(self, structure: Structure, insert_sp, combination):
        for site in combination:
            structure.append(insert_sp, structure[site].frac_coords)
    def insert_charge_balance_specie(self, structure: Structure, charge_balance_specie, combination,idx_sp_to_insert):
        for site in combination:
            structure.append(charge_balance_specie,idx_sp_to_insert[site])




