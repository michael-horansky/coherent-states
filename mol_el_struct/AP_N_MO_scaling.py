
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
from AP_catalogue import N_MO_AP

params = N_MO_AP.process_cmd_args()

cur_molecule = params["mol"]
if cur_molecule not in mol_catalogue.keys():
    raise Exception(f"Molecule \"{cur_molecule}\" not known.")


# System params
abf_basis = params["basis"]
number_of_NOs = params["N_MO"]
idx = params["idx"]

# Run params
N = params["N"]

# s build
hybrid = params["hybrid"]
# s_meta
min_tries = params["min_tries"]
max_tries = params["max_tries"]
heur = params["heur"]
# p method
method = params["method"]
# p meta
pr = params["pr"]
sym = params["sym"]



system_label = functions.system_label(mol = cur_molecule, basis = abf_basis, N_MO = number_of_NOs)
dataset_label = functions.dataset_label(p_method = method, idx = idx, hybrid = hybrid)

if number_of_NOs == 0:
    number_of_NOs = None


# We prepare the journal properties
journal.set_yes(True)


mol_solver = ground_state_solver(system_label)

mol_solver.load_data(["molecule", "self_analysis", "measured_datasets"], load_specific_datasets = [dataset_label])

# If the dataset doesn't exist, we create it
if dataset_label not in mol_solver.ds:
    mol_solver.load_data(["molecule", "self_analysis"])
    mol_solver.create_dataset(
        label = dataset_label,
        hybrid = hybrid,
        s_meta = {
            'min_tries' : min_tries,
            'max_tries' : max_tries,
            'heur' : heur
            },
        p_method = method,
        # kwargs
        pr = pr,
        sym = sym
        )

mol_solver.ds[dataset_label].add_states_until(target_N = N)

mol_solver.ds[dataset_label].print_quick_output_table()



journal.close_journal()


