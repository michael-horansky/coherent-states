
import numpy as np
import scipy as sp

import mol_solver_degenerate

from project_management_utils import journal

import matplotlib.pyplot as plt

journal.set_max_row_width(238)

#from matplotlib.pyplot import plt


cur_molecule = 'N2'
abf_basis = "cc-pvdz"
N_MO = 11

sys_id = f"ccpVDZ_N_MO={N_MO}"

ds_id = "H_CO_S"
N_rep = 20
N = 50
N_sub = 50
rs = "rp"
freeze_basis = True

# Dataset label
ds_labels = []
for i in range(N_rep):
    ds_label = f"{ds_id}_i{i}_{N}_{N_sub}"
    if rs != "ai":
        ds_label += f"_{rs}"
    if freeze_basis == False:
        ds_label += "_nf"
    ds_labels.append(ds_label)


cur_solver = mol_solver_degenerate.ground_state_solver(f"{cur_molecule}_{sys_id}_dist=1.0")
cur_solver.load_data(["molecule", "self_analysis", "measured_datasets"], ds_labels)





#cur_solver.plot_datasets_extra()

aggview = cur_solver.aggregator.create_view()

#print(f"\n\n{cur_solver.aggregator.data[:10]}\n\n")


aggview.average_on_param("E [H]", "ds")
aggview.print_groups(['N'])


E_avg = 0
E_avg_err = 0

for i in range(len(aggview.data)): # TODO this shouldn't be here
    if aggview.data[i]['E [H]'][0] < E_avg:
        E_avg, E_avg_err = aggview.data[i]['E [H]']

dE = E_avg - cur_solver.FCI_sol['E']

H_in_K = 315775.326864009 # tha value of 1 Hartree in Kelvin
def H_to_K(x):
    return(x * H_in_K)
def K_to_H(x):
    return(x / H_in_K)

journal.enter("Printing aggregated solution properties")
journal.print_itemize({
    "E_ground" : f"{E_avg:0.6f} H += {E_avg_err * 1000000:0.3f} uH",
    "missing bit" : f"{dE * 1000:0.3f} mH += {E_avg_err * 1000000:0.3f} uH",
    "missing bit in Kelvin" : f"{H_to_K(dE):0.3f} K += {H_to_K(E_avg_err):0.3f} K",
    })
journal.exit()

for i in range(len(aggview.data)): # TODO this shouldn't be here
    if aggview.data[i]['N'][0] == 1:
        aggview.data[i]['E [H]'] = (cur_solver.LE_sol['E'], 0)


output = aggview.get_data(['N', 'E [H]'])
#plt.errorbar(output['N']['v'], output['E [H]']['v'], yerr = output['E [H]']['e'])
#plt.show()

aggview.apply_transformation("score_CISD")

aggview.print_groups(['N'])



score_output = aggview.get_data(['N', 'score_CISD'])





linfit_xspace = np.linspace(0.0, 1.0, 3)
min_N = 25 # do not consider lower values of N for the fit

measured_datalines = []
fitted_datalines = []

trim_N_space = []
trim_E_space = []
trim_E_err_space = []
for j in range(len(output['N']['v'])):
    if output['N']['v'][j] >= min_N:
        trim_N_space.append(output['N']['v'][j])
        trim_E_space.append(output['E [H]']['v'][j]  - cur_solver.FCI_sol['E'])
        trim_E_err_space.append(output['E [H]']['e'][j])



sqinv_N_space = np.array(1/np.sqrt(output['N']['v']))
sqinv_E_space = np.array(output['E [H]']['v']) - cur_solver.FCI_sol['E']
sqinv_E_err_space = np.array(output['E [H]']['e'])

trim_sqinv_N_space = np.array(1/np.sqrt(trim_N_space))
trim_sqinv_E_space = np.array(trim_E_space)
#trim_sqinv_E_err_space = np.array(1/np.sqrt(trim_E_err_space))

res = sp.stats.linregress(trim_sqinv_N_space, trim_sqinv_E_space)

l_best = res.slope
l_err = res.stderr
c_best = res.intercept
c_err = res.intercept_stderr

E_zero = c_best
E_zero_err = c_err

dE_fit = E_zero - cur_solver.FCI_sol['E']


E_chemacc = 1.59472e-3 # in Hartree



journal.enter("Printing fit properties")
journal.print_itemize({
    "E_ground intercept" : f"{c_best * 1000:0.6f} mH += {c_err * 1000000:0.3f} uH",
    "E_ground intercept in Kelvin" : f"{H_to_K(c_best):0.3f} K += {H_to_K(c_err):0.3f} K",
    "Chemical accuracy" : f"{E_chemacc * 1000:0.3f} mH = {H_to_K(E_chemacc):0.3f} K"
    })
journal.exit()


# ----------------------------------- Plot ------------------------------------

fig = plt.figure(figsize=(14,6))
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2)

cmap = plt.get_cmap("tab10")

color_fci = cmap(0)
color_cisd = cmap(1)
color_chemacc = cmap(4)
color_ds = cmap(2)
color_linfit = cmap(3)
color_intercept = cmap(2)
color_interr = cmap(3)


#plt.suptitle(r"Zombie state hybrid sampling on ${\rm N}_2$ (avg over 20 runs)")

# ------------------ Plot 1: straight ahead
emDash = u'\u2014'

ax1.set_title("Minimal energy eigenvalue as a fraction of the CISD{0}FCI interval".format(emDash))
ax1.set_xlabel(r"Sample basis size")
ax1.set_ylabel(r"$(E - E_{\rm FCI}) / (E_{\rm CISD} - E_{\rm FCI})$ [H]")


ax1.errorbar(score_output['N']['v'], 1-score_output['score_CISD']['v'], yerr = score_output['score_CISD']['e'], capsize = 2, color = color_ds, label = "MC calc.")

ax1.axhline(y = 0.0, linestyle = "dashed", label = r"$E_{\rm FCI}$", color = color_fci)
ax1.axhline(y = 1.0, linestyle = "dashed", label = r"$E_{\rm CISD}$", color = color_cisd)

ax1.axhline(y = (E_chemacc) / (cur_solver.LE_sol['E'] - cur_solver.FCI_sol['E']), linestyle = "dashed", label = r"Chemical accuracy", color = color_chemacc)


# Format yticks as percent
vals = ax1.get_yticks()
ax1.set_yticklabels(['{:,.0%}'.format(x) for x in vals])

ax1.legend(loc=1)

# ------------------ Plot 2: 1/sqrt linfit








ax2.set_title(r"Extrapolation using $1/\sqrt{N}$ fitting")
ax2.set_xlabel(r"Sample basis size $N_{\rm trim}$")
ax2.set_ylabel(r"$E - E_{\rm FCI}$ [mH]")


secax_y = ax2.secondary_yaxis(
    'right', functions=(H_to_K, K_to_H))
secax_y.set_ylabel(r'$E - E_{\rm FCI}\ [K]$')

ax2.errorbar(sqinv_N_space, sqinv_E_space, yerr = sqinv_E_err_space, fmt = "x", capsize = 2, color = color_ds, label = "MC calc.")

ax2.plot(linfit_xspace, l_best * linfit_xspace + c_best, color = color_linfit, label = "linfit")


ax2.axhline(y = 0, linestyle = "dashed", label = r"$E_{\rm FCI}$", color = color_fci)
ax2.axhline(y = cur_solver.LE_sol["E"] - cur_solver.FCI_sol["E"], linestyle = "dashed", label = r"$E_{\rm CISD}$", color = color_cisd)

ax2.axhline(y = E_chemacc, linestyle = "dashed", label = r"Chemical accuracy", color = color_chemacc)

ax2.get_yaxis().get_major_formatter().set_useOffset(False)

# Transformed ticks
N_ticks = np.array([1, 2, 3, 4, 5, 10, 20, 100])
N_minorticks = np.concatenate((np.arange(1, 11), 10*np.arange(1, 11)))

ax2.set_xticks(1 / np.sqrt(N_ticks))
ax2.set_xticks(1 / np.sqrt(N_minorticks), minor = True)
ax2.set_xticklabels(N_ticks)

vals = ax2.get_yticks()
ax2.set_yticklabels([str(int(x * 1000)) for x in vals])


ax2.legend(loc=2)

plt.show()








journal.close_journal()
