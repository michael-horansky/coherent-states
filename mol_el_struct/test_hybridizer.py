
import mol_solver_degenerate

from project_management_utils import journal

import matplotlib.pyplot as plt

journal.set_max_row_width(238)

#from matplotlib.pyplot import plt


cur_molecule = 'N2'
abf_basis = "cc-pvdz"
N_MO = 10

sys_id = f"ccpVDZ_N_MO={N_MO}"

ds_id = "RNCS-C"
N_rep = 1
N = 5
N_sub = 5
rs = "rp"
freeze_basis = True

# Dataset label

base_label = f"{ds_id}_{N}_{N_sub}"
if rs != "ai":
    base_label += f"_{rs}"
if freeze_basis == False:
    base_label += "_nf"

ds_labels = [base_label, "H_" + base_label]


cur_solver = mol_solver_degenerate.ground_state_solver(f"{cur_molecule}_{sys_id}_dist=1.0")
cur_solver.load_data(["molecule", "self_analysis", "measured_datasets"], ds_labels)



cur_solver.hybridize_dataset(base_label, base_label + "_H")


cur_solver.plot_datasets_extra()

"""
cur_solver.aggregator.print_description()

#cur_solver.plot_datasets_extra()

aggview = cur_solver.aggregator.create_view()

#print(f"\n\n{cur_solver.aggregator.data[:10]}\n\n")

aggview.filter_by_param("ds", ds_labels[0] + "_H")

aggview.print_groups(['N'])

aggview.average_on_param("E [H]", "ds")


output = aggview.get_data(['N', 'E [H]'])
plt.errorbar(output['N']['v'], output['E [H]']['v'], yerr = output['E [H]']['e'])
plt.show()

aggview.apply_transformation("score")

aggview.print_groups(['N'])


aggview.print_groups(['N'])


output = aggview.get_data(['N', 'score'])


plt.errorbar(output['N']['v'], output['score']['v'], yerr = output['score']['e'])
plt.show()
"""
journal.close_journal()

