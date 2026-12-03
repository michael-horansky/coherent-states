# -----------------------------------------------------------------------------
# ------------------------------- class Dataset -------------------------------
# -----------------------------------------------------------------------------
# An instance of this class represents one dataset possessed by a Solver class.
# Each dataset possesses the following objects:
#   -s ('sample basis'): an instance of Sample_Basis
#   -p ('parameter sampler'): an instance of Parameter_Sampler


from dataset.Sample_Basis import Sample_Basis
from dataset.Parameter_Sampler import Parameter_Sampler

from project_management_utils.Correspondent import Correspondent

class Dataset():

    data_groups = {
        'Sample_Basis' : 'pkl', # sampled vectors, H matrix, calc durations...
        'Parameter_Sampler' : 'pkl' # parameter sampling distribution props
        }

    default_params = {
        'add_best_of_subsample' : {
            'min_tries' : 1,
            'max_tries' : 100,
            'max_cond' : 1e8,
            'heur' : 'struct',
            'reject_high_overlap' : False
            }
        }

    @classmethod
    def load(cls, label, solver):
        # loads the appropriate disk jockey data group and returns an instance.
        if label not in solver.disk_jockey.data_nodes.keys():
            solver.log.warning(f"Requested dataset '{label}' not associated with a data node.")
            # NOTE maybe add a prompt 'force creation of data node?'
        elif label in solver.ds:
            solver.log.warning(f"Requested dataset '{label}' initialised during computation session. Loading aborted to not overwrite session data.")
        else:
            solver.log.enter(f"Loading dataset '{label}'", 4)
            solver.disk_jockey.load_data([label])

            s_data = solver.disk_jockey.data_bulks[label]['Sample_Basis']
            s_meta = solver.disk_jockey.metadata[label]['Sample_Basis']
            p_data = solver.disk_jockey.data_bulks[label]['Parameter_Sampler']
            p_meta = solver.disk_jockey.metadata[label]['Parameter_Sampler']

            loaded_s = Sample_Basis.load(solver, s_data)
            loaded_p = Parameter_Sampler.load(p_data)

            res = cls(label, solver, s = loaded_s, p = loaded_p, s_meta = s_meta, p_meta = p_meta, create_data_group = False)

            if res.s.N > 0:
                res.log.enter(f"Dataset with {res.s.N} sample basis states loaded.")
                res.print_quick_output_table()
                res.log.exit()
            else:
                res.log.write("Empty dataset loaded.")

            res.save_to_aggregator()

            solver.log.exit()

            return res

    def __init__(self, label, solver, s, p, s_meta, p_meta, create_data_group = True):
        # label is the identifying string
        # solver is the solver
        # s is an instance of Sample_Basis
        # p is an instance of Parameter_Sampler
        # s_meta is the proper metadata dict
        # p_meta is the proper metadata dict

        # Head

        self.label = label

        self.solver = solver

        self.log = Correspondent({"ID" : "ds_" + self.label, "label" : self.label, "color" : ("yellow", True)})

        # Body validation

        #if 'method' not in s_meta:
        #    self.log.error(f"s_meta missing required key 'method'. Assign a string identifier of the method used to obtain this dataset to the key.")
        if 'params' not in s_meta:
            self.log.warning(f"s_meta passed with no 'params' key. Are you sure you have uniquely identified the process with which this dataset was created?")

        # Body

        self.s = s
        self.p = p

        self.s_meta = s_meta
        self.p_meta = p_meta


        self.log.enter(f"Dataset '{self.label}' initialised.", 4)

        self.log.write("Basis sample:")
        self.log.print_itemize(self.s_meta)

        self.log.write(f"Parameter sampler type: {self.p_meta['p_method']}")



        if create_data_group:
            self.solver.disk_jockey.create_data_nodes({self.label : Dataset.data_groups})
        self.save()

        self.log.exit()

    def save(self):
        # overwrites the proper group's data bulks
        self.solver.disk_jockey.commit_datum_bulk(self.label, 'Sample_Basis', self.s.dump())
        self.solver.disk_jockey.commit_metadatum(self.label, 'Sample_Basis', self.s_meta)
        self.solver.disk_jockey.commit_datum_bulk(self.label, 'Parameter_Sampler', self.p.dump())
        self.solver.disk_jockey.commit_metadatum(self.label, 'Parameter_Sampler', self.p_meta)

        self.solver.disk_jockey.save_data(data_groups = [self.label])

    def save_to_aggregator(self):
        for n in range(self.s.N):
            cur_dp = {
                'ds' : self.label,
                'E [H]' : self.s.E_ground[n],
                'N' : n + 1,
                'p_method' : self.p_meta['p_method'],
                # scoring props
                'E_ref' : self.solver.reference_state_energy,
                'E_FCI' : self.solver.FCI_sol.get('E', None),
                'E_CISD' : self.solver.LE_sol.get('E', None)
                }

            for meta_param, meta_val in self.p_meta['p_method_args'].items():
                cur_dp[meta_param] = meta_val

            for meta_param, meta_val in self.s_meta['params'].items():
                cur_dp[meta_param] = meta_val

            self.solver.aggregator.add_dp(cur_dp)

    def save_last_dp_to_aggregator(self):
        cur_dp = {
            'ds' : self.label,
            'E [H]' : self.s.E_ground[-1],
            'N' : self.s.N + 1,
            'p_method' : self.p_meta['p_method'],
            # scoring props
            'E_ref' : self.solver.reference_state_energy,
            'E_FCI' : self.solver.FCI_sol.get('E', None),
            'E_CISD' : self.solver.LE_sol.get('E', None)
            }

        for meta_param, meta_val in self.p_meta['p_method_args'].items():
            cur_dp[meta_param] = meta_val

        for meta_param, meta_val in self.s_meta['params'].items():
            cur_dp[meta_param] = meta_val

        self.solver.aggregator.add_dp(cur_dp)



    def get_method_kwargs(self, method):
        res = {}
        for kw, default in Dataset.default_params[method].items():
            res[kw] = self.s_meta['params'].get(kw, default)
        return res


    def add_state(self, S_ID = None):

        self.s.add_best_of_subsample(
                sampler_inst = self.p,
                S_ID = S_ID,
                **self.get_method_kwargs('add_best_of_subsample')
            )
        self.log.write("Saving...")
        self.save()
        self.save_last_dp_to_aggregator()

    def add_states(self, N = 1):

        if not isinstance(N, int):
            self.log.error(f"N must be of type 'int'. Provided type: {type(N)}.", err = TypeError)

        N_old = self.s.N
        N_new = N_old + N

        min_tries = self.s_meta['params'].get('min_tries', Dataset.default_params['add_best_of_subsample']['min_tries'])

        if N == 1:
            self.log.enter(f"Conditioned sampling adds 1 state to the current {N_old}, each taken from at least {min_tries} candidates")
            self.add_state()
            self.log.exit()
            return

        max_tau = min_tries * ( N_new * (N_new + 1) / 2 - N_old * (N_old + 1) / 2 )

        msg = f"Conditioned sampling adds {N} states to the current {N_old}, each taken from at least {min_tries} candidates"
        sem_A = self.log.enter(msg, 1, semaphored = True, label = 'sampling', width = 30, tau_space = max_tau, update_on_every_tick = True)

        for n in range(N):
            self.add_state(S_ID = sem_A)

        self.log.exit()

    def add_states_until(self, target_N):

        if not isinstance(target_N, int):
            self.log.error(f"target_N must be of type 'int'. Provided type: {type(target_N)}.", err = TypeError)

        if not target_N > self.s.N:
            self.log.warning(f"target_N (provided as {target_N}) must be greater than the current sample size ({self.s.N}). Aborting.")
            return

        delta_N = target_N - self.s.N

        self.add_states(N = delta_N)


    # ---------------------------- print funcs --------------------------------

    def print_quick_output_table(self):

        quick_output_table = []
        quick_output_table_col_names = ["E g.s.", "<z|H|z>", "S cond", "% sol"]
        quick_output_table_row_names = []
        for n in range(self.s.N):
            quick_output_table_row_names.append(f"{n + 1} states")
            quick_output_table.append([self.s.E_ground[n], self.s.H[n][n].real, self.s.S_cond[n], f"{self.solver.E_frac_CISD(self.s.E_ground[n]) if self.s.hybridize else self.solver.E_frac(self.s.E_ground[n]):.1%}" ])
        quick_output_table_row_names[0] = "1 state"
        self.log.print_table("Outputs", quick_output_table_col_names, quick_output_table_row_names, quick_output_table)

    def print_extrapolate(self):
        csv_sol = []
        for n in range(self.s.N):
            csv_sol.append({"N" : n + 1, "E [H]" : self.s.E_ground[n]})

        E_zero, E_zero_err = self.solver.extrapolate_by_inverse_sqrt()

        self.log.write(f"Value of lin fit at x = 0: {E_zero} +- {E_zero_err}.sigma_0, where sigma_0 is the error on a single datapoint.")

    # ----------------------------- output funcs ------------------------------

    def get_trend(self):
        N_space = []
        E_space = []
        for n in range(self.s.N):
            N_space.append(n + 1)
            E_space.append(self.s.E_ground[n])
        return (N_space, E_space)







"""
# We estimate the error on a single-basis-state energy estimate
N_err_est = 10

self.log.enter("Estimating the error on an N=1 dataset", semaphored = True, tau_space = np.linspace(0, N_err_est, 100 + 1))

E_err_min = []
for n in range(N_err_est):
    cur_err_sample = CS_sample(self, CS_Qubit, add_ref_state = True)
    cur_rand_X = functions.sample_with_autocorrelation_safe(means, cov, N_subsample - N_no_cov)
    # ...and some without
    cur_rand_X_no_cov = np.random.randn(N_no_cov, 2 * self.N_MO) * np.sqrt(variances) + means

    #if randomise_signs:
    cur_rand_X = cur_rand_X * functions.randsign_mask(cur_rand_X.shape, randomise_signs)
    cur_rand_X_no_cov = cur_rand_X_no_cov * functions.randsign_mask(cur_rand_X_no_cov.shape, randomise_signs)

    cur_raw_Z_sample = [
        np.zeros((N_subsample, self.N_MO), dtype = complex),
        np.zeros((N_subsample, self.N_MO), dtype = complex)
        ]

    for n_sub in range(N_subsample - N_no_cov):
        for i in range(self.N_MO):
            cur_raw_Z_sample[0][n_sub][i] = cur_rand_X[n_sub][spat_to_spin_idx("a", i)]
            if self.HF_method == "RHF":
                cur_raw_Z_sample[1][n_sub][i] = cur_raw_Z_sample[0][n_sub][i]
            elif self.HF_method == "UHF":
                cur_raw_Z_sample[1][n_sub][i] = cur_rand_X[n_sub][spat_to_spin_idx("b", i)]
    # ...then the no cov elements.
    for n_sub in range(N_no_cov):
        for i in range(self.N_MO):
            cur_raw_Z_sample[0][N_subsample - N_no_cov + n_sub][i] = cur_rand_X_no_cov[n_sub][spat_to_spin_idx("a", i)]
            if self.HF_method == "RHF":
                cur_raw_Z_sample[1][N_subsample - N_no_cov + n_sub][i] = cur_raw_Z_sample[0][N_subsample - N_no_cov + n_sub][i]
            elif self.HF_method == "UHF":
                cur_raw_Z_sample[1][N_subsample - N_no_cov + n_sub][i] = cur_rand_X_no_cov[n_sub][spat_to_spin_idx("b", i)]

    cur_subsample = []
    for n_sub in range(N_subsample):

        rand_z_alpha = CS_Qubit(self.N_MO, self.S_alpha, cur_raw_Z_sample[0][n_sub])
        rand_z_beta = CS_Qubit(self.N_MO, self.S_beta, cur_raw_Z_sample[1][n_sub])
        cur_subsample.append([rand_z_alpha, rand_z_beta])

    cur_err_sample.add_best_of_subsample(cur_subsample, condition = matrix_condiE_groundtion, reject_high_overlap = True)
    E_err_min.append(cur_err_sample.E_ground[-1])

    self.log.update_semaphor_event(n + 1)

self.log.exit("Error evaluation")

E_base = np.std(E_err_min)
"""
