"""
Structure matcher used to remove symmetry-equivalent structures during blueprint generation.

IMPORTANT: this file is a re-implementation written for this code bundle. It is NOT the original
ModifiedStructureMatcher module that was used to generate the data of the study (a trimmed version of
pymatgen's StructureMatcher written to work around a memory issue), and that original module is not
included here. This re-implementation exposes the same interface and relies directly on pymatgen's
StructureMatcher with its default tolerances (ltol=0.2, stol=0.3, angle_tol=5). The resulting groups of
equivalent structures, and hence the numbers of unique structures, may therefore differ slightly from those
obtained with the original module. The two methods called by the blueprint scripts are provided:
  - group_structures(structures): groups of equivalent structures (pymatgen behaviour)
  - remove_matching_structures(reference_list, to_reduce_list, compare_only_list_together=True):
    structures of to_reduce_list that match none of the structures of reference_list
"""
from pymatgen.analysis.structure_matcher import StructureMatcher


class ModifiedStructureMatcher(StructureMatcher):

    def remove_matching_structures(self, reference_list, to_reduce_list, compare_only_list_together=True):
        """
        Returns the structures of to_reduce_list that do not match any structure of reference_list.

        compare_only_list_together=True: both lists are assumed to be already reduced (unique structures),
        so structures are only compared across the two lists.
        compare_only_list_together=False: to_reduce_list is first reduced with group_structures().
        """
        if not compare_only_list_together:
            to_reduce_list = [group[0] for group in self.group_structures(to_reduce_list)]
        return [stt for stt in to_reduce_list
                if not any(self.fit(ref_stt, stt) for ref_stt in reference_list)]




