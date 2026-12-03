
###############################################################################
########################## CALCULATION ACCESS POINT ###########################
###############################################################################
# This is an access point for the simulation which calculates the mol-el g.s. E
# for varying number of MOs

import numpy as np
import matplotlib.pyplot as plt

from pyscf import gto, scf, fci

from project_management_utils import journal

from mol_solver_degenerate import ground_state_solver

from coherent_states.CS_Thouless import CS_Thouless

import functions

from molecules_abstract import *

# AP header
from AP_catalogue import prepare_N_MO_AP

params = prepare_N_MO_AP.process_cmd_args()

cur_molecule = params["mol"]
if cur_molecule not in mol_catalogue.keys():
    raise Exception(f"Molecule \"{cur_molecule}\" not known.")


# System params
abf_basis = params["basis"]
number_of_NOs = params["N_MO"]
HF_method = params["HF"]
scale = params["scale"]


system_label = functions.system_label(mol = cur_molecule, basis = abf_basis, N_MO = number_of_NOs)

if number_of_NOs == 0:
    number_of_NOs = None


# We prepare the journal properties
journal.set_yes(True)


mol_solver = ground_state_solver(system_label)

mol_solver.initialise_molecule(mol = cur_molecule, scale = scale, HF_method = HF_method, basis = abf_basis, N_MO = number_of_NOs)

mol_solver.full_CI_sol()
mol_solver.find_LE_solution("SE", diag_alg = "SCF")

mol_solver.save_data()


journal.close_journal()


