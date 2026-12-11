from pymatgen.core import Structure
import shutil
import os
import time
import numpy as np
import re
import gzip
from datetime import datetime
##########################################################################
def universal_structure_opener(filename,oxidation_dict=None,compressed=True,verbose=False):
    """
    Pierre-Luc: ??, 2025.
    Pablo: June 17, 2025
    This function allows to open .txt and .txt.gz files used in Phase II. 
    The structure of the input file can by any list of X structures or materials (POSCAR format), written in clear (.txt) or compressed (.txt.gz). There is a header and a trailer that date the file.
    The structure of the output is a list of Structure objects.

    Inputs:
        filename: str. Path to the input file.
    Args:
        oxidation_dict: dict or None. Decorator that provides oxidation number when constructing Structure objects. Default to None.
        compressed: bool. Whether the input file was zipped using gzip or if it's a .txt file. Default to True.
        verbose: bool. Print the time it took to open the file, and the time it took to reconstruct the structures (seconds). Default to False.
   Returns:
        all_stts: list(Structure).
   """
    start_time = time.perf_counter()
    all_stts = []
    if compressed:
        opener = gzip.open
        read_mode = 'rb'
    else:
        opener = open
        read_mode = 'r'
    with opener(filename,read_mode) as stt_f:
        
        # Read the lines in the file, without the header and footer lines
        if compressed:
            lines = stt_f.read().decode().splitlines()
        else:
            lines = stt_f.read().splitlines()
        lines = lines[1:-1]
        
        # Read the poscar from the file, one by one
        curr_line_idx = 0
        structures = []
        while curr_line_idx < len(lines):
            # Determine the number of atoms in the current poscar
            first_line = lines[curr_line_idx]
            nb_els = np.sum([int(s) for s in re.findall("\d+", first_line)])
            
            # Read the current poscar and parse it into a pymatgen Structure
            nb_lines_in_poscar = nb_els + 8
            struct = Structure.from_str(
                '\n'.join(lines[curr_line_idx: curr_line_idx + nb_lines_in_poscar]), 
                'poscar'
            )
            if oxidation_dict is not None:
                struct.add_oxidation_state_by_element(oxidation_dict)
            
            structures.append(struct)
            
            # Increment the current line index to point to the next poscar
            curr_line_idx += nb_lines_in_poscar
    
    return structures
##########################################################################
def structure_opener(filename,oxidation_dict=None,compressed=True,verbose=False):
    """
    Pablo: May 27, 2025.
    This function allows to open .txt and .txt.gz files used in Phase II. 
    The structure of the input file must be a concatenated list of X structures (POSCAR format) for 1 material, written in clear (.txt) or compressed (.txt.gz). There is a header and a trailer that date the file.
    The structure of the output is a list of Structure objects.

    Inputs:
        filename: str. Path to the input file.
    Args:
        oxidation_dict: dict or None. Decorator that provides oxidation number when constructing Structure objects. Default to None.
        compressed: bool. Whether the input file was zipped using gzip or if it's a .txt file. Default to True.
        verbose: bool. Print the time it took to open the file, and the time it took to reconstruct the structures (seconds). Default to False.
   Returns:
        all_stts: list(Structure).
   """
    if verbose:
        start_time = time.perf_counter()
    # Initialize a list for the Structure objects
    all_stts = []
    if compressed:
        opener = gzip.open
        read_mode = 'rb'
    else:
        opener = open
        read_mode = 'r'
    with opener(filename,read_mode) as stt_f:
        #next(stt_f) # Skip the header
        # Skip the header and the lattice part
        [next(stt_f) for i in range(7)]
        if compressed:
            first_str = next(stt_f).decode()
        else:
            first_str = next(stt_f)
        # Extract and sum the number of elements from the section associated
        nb_els = np.sum([int(s) for s in re.findall("\d+", first_str)])
        lattice = 8
        stt_f.seek(0) # Go back to the beginning
        if compressed:
            lines = stt_f.read().decode().splitlines()
        else:
            lines = stt_f.read().splitlines()
    if verbose:
        print("All structures extracted in",time.perf_counter()-start_time,"s.")
        start_time = time.perf_counter()
    nb_poscar = int((len(lines)-2)/(nb_els+8)) # Size of the poscar in lines
    for jj in range(nb_poscar):
        # Reconstruct Structure object
        stt = Structure.from_str('\n'.join(lines[1+(lattice+nb_els)*jj:(jj+1)*(lattice+nb_els)+1]), 'poscar')
        # Add oxidation states to Structure object
        if oxidation_dict is not None:
            stt.add_oxidation_state_by_element(oxidation_dict)
        all_stts.append(stt)
    if verbose:
        print("All structures reconstructed in",time.perf_counter()-start_time,"s.")
    return all_stts
##########################################################################
def structure_saver(filename,all_stts,compressed=True,verbose=True):
    """
    Pablo: May 27, 2025.
    This function allows to save a list of X structures for 1 material into a .txt or .txt.gz file used in Phase II. 
    The structure of the input must be a list of Structure objects (pymatgen).
    The structure of the output file is a concatenated list of X structures (POSCAR format), written in clear (.txt) or compressed (.txt.gz). The file is dated by a header and a trailer.

    Inputs:
        filename: str. Path of the output file.
        all_stts: list(Structure). List of pymatgen Structure objects.
    Args:
        compressed: bool. Whether the output file needs to be zipped using gzip or saved to a .txt file. Default to True.
        verbose: bool. Remind if the file was compressed = create a .txt.gz and delete the previous .txt file. Default to True.
    """
    with open(filename, 'w') as fn_structures:
        # Header
        fn_structures.write('Structures file initiated at '+datetime.now().strftime("%d/%m/%Y %H:%M:%S")+'\n')
        nb_stts = len(all_stts)
        for stt in all_stts:
            fn_structures.write(stt.to(fmt='poscar'))
         # Date the end times
        fn_structures.write('Structures file terminated at '+datetime.now().strftime("%d/%m/%Y %H:%M:%S")+'\n')
    if compressed:
        # from https://www.quora.com/How-do-I-compress-a-text-file-in-Python
        # Specify the input and output file paths
        input_file = filename  # Original text file
        output_file = filename+'.gz'  # Compressed file
        # Compress the text file
        with open(input_file, 'rb') as f_in:
            with gzip.open(output_file, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        # Delete the input file
        os.remove(input_file)
        if verbose:
            print(f'File {input_file} has been compressed to {output_file}, then deleted.')
##########################################################################
def partial_structure_opener(filename,start=0,end=None,oxidation_dict=None,compressed=True,verbose=False):
    """
    Pablo: May 27, 2025.
    This function allows to open a range [start:end] of structures from .txt and .txt.gz files used in Phase II. 
    The structure of the input file must be a concatenated list of X structures (POSCAR format) for 1 material, written in clear (.txt) or compressed (.txt.gz). There is a header and a trailer that date the file.
    The structure of the output is a list of Structure objects.

    Inputs:
        filename: str. Path to the input file.
    Args:
        start: int. Which structure ID to start extracting. Default to 0.
        end: int or None. Which structure ID to stop extraction (end ID is not considered). Default to None.
        oxidation_dict: dict or None. Decorator that provides oxidation number when constructing Structure objects. Default to None.
        compressed: bool. Whether the input file was zipped using gzip or if it's a .txt file. Default to True.
        verbose: bool. Print the time it took to open the file, and the time it took to reconstruct the structures (seconds). Default to False.
    Returns:
        all_stts: list(Structure).
    """
    if verbose:
        start_time = time.perf_counter()
    # Initialize a list for the Structure objects
    all_stts = []
    if compressed:
        opener = gzip.open
        read_mode = 'rb'
    else:
        opener = open
        read_mode = 'r'
    with opener(filename,read_mode) as stt_f:
        # Skip the header and the lattice part
        [next(stt_f) for i in range(7)]
        if compressed:
            first_str = next(stt_f).decode()
        else:
            first_str = next(stt_f)
        # Extract and sum the number of elements from the section associated
        nb_els = np.sum([int(s) for s in re.findall("\d+", first_str)])
        lattice = 8
        stt_f.seek(0)
        if compressed:
            lines = stt_f.read().decode().splitlines()
        else:
            lines = stt_f.read().splitlines()
    if verbose:
        print("All structures extracted in",time.perf_counter()-start_time,"s.")
        start_time = time.perf_counter()
    nb_poscar = int((len(lines)-2)/(nb_els+8)) # Size of the poscar in lines
    if end is None:
        end = nb_poscar
    for jj in range(start,end):
        # Reconstruct Structure object
        stt = Structure.from_str('\n'.join(lines[1+(lattice+nb_els)*jj:(jj+1)*(lattice+nb_els)+1]), 'poscar')
        # Add oxidation states to Structure object
        if oxidation_dict is not None:
            stt.add_oxidation_state_by_element(oxidation_dict)
        all_stts.append(stt)
    return all_stts
##########################################################################
def structure_counter(filename,compressed=True,verbose=False):
    """
    Pablo: May 27, 2025.
    This function allows to count the number of structures from .txt and .txt.gz files used in Phase II. 
    The structure of the input file must be a concatenated list of X structures (POSCAR format) for 1 material, written in clear (.txt) or compressed (.txt.gz). There is a header and a trailer that date the file.
    The structure of the output is a int, the number of structures in the file.

    Inputs:
        filename: str. Path to the input file.
    Args:
        compressed: bool. Whether the input file was zipped using gzip or if it's a .txt file. Default to True.
        verbose: bool. Print the time it took to open the file (seconds). Default to False.
    Returns:
        nb_poscar: int.
    """
    if verbose:
        start_time = time.perf_counter()
    # Initialize a list for the Structure objects
    all_stts = []
    if compressed:
        opener = gzip.open
        read_mode = 'rb'
    else:
        opener = open
        read_mode = 'r'
    with opener(filename,read_mode) as stt_f:
        # Skip the header and the lattice part
        [next(stt_f) for i in range(7)]
        if compressed:
            first_str = next(stt_f).decode()
        else:
            first_str = next(stt_f)
        # Extract and sum the number of elements from the section associated
        nb_els = np.sum([int(s) for s in re.findall("\d+", first_str)])
        lattice = 8
        stt_f.seek(0)
        if compressed:
            lines = stt_f.read().decode().splitlines()
        else:
            lines = stt_f.read().splitlines()
    if verbose:
        print("All structures extracted in",time.perf_counter()-start_time,"s.")
    nb_poscar = int((len(lines)-2)/(nb_els+8)) # Size of the poscar in lines
    return nb_poscar
