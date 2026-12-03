# -----------------------------------------------------------------------------
# ---------------------------- class Sample_Basis -----------------------------
# -----------------------------------------------------------------------------
# Each instance represents a collection of coherent states, together with their
# overlap and Hamiltonian matrices and other derived properties.
# ---------- Storage
# Each instance possesses the method 'dump', which returns a representative
# object.
# The class possesses the method 'load', which returns an instance of the class
# initialised from the same representative object.

from coherent_states.CS_base import CS_Base
import numpy as np
import scipy as sp

from coherent_states.CS_catalogue import CS_catalogue

from project_management_utils.Correspondent import Correspondent

EPS = np.finfo(float).eps # machine precision. Used to score parameters by condition number.

def lowest_eigenval_safe(H, S, tol = 1e-14):
    # Safe min eigenval solver
    # H : matrix whose eigenvalue we're solving
    # S : overlap matrix for basis
    try:
        return(sp.linalg.eigh(H, S, eigvals_only=True, subset_by_index=[0, 0])[0].real)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(S)
        keep = w > tol * w.max()
        X = U[:, keep] / np.sqrt(w[keep])
        return(np.linalg.eigvalsh(X.conj().T @ H @ X)[0].real)


class Sample_Basis:

    # -------------------------------------------------------------------------
    # --------------------------- class properties ----------------------------
    # -------------------------------------------------------------------------

    # ------------------------------ properties -------------------------------

    Sample_Basis_Correspondent = Correspondent({"ID" : "SamBa", "label" : "S. Basis", "color" : ("magenta", False)})

    # -------------------------------- methods --------------------------------

    @classmethod
    def load(cls, solver, obj):

        CS_class = obj['CS_class']
        hybridize = obj['hybridize']
        z_tensor = obj['z_tensor']
        S = obj['S']
        H = obj['H']
        S_cond = obj['S_cond']
        E_ground = obj['E_ground']
        S_hybrid = obj['S_hybrid']
        H_hybrid = obj['H_hybrid']
        duration = obj['duration']

        loaded_sample = cls(solver, CS_class, add_ref_state = False, hybridize = hybridize)

        for n in range(len(z_tensor)):
            loaded_sample.basis.append([
                CS_catalogue[loaded_sample.CS_class](loaded_sample.M, loaded_sample.S_alpha, z_tensor[n][0]),
                CS_catalogue[loaded_sample.CS_class](loaded_sample.M, loaded_sample.S_beta, z_tensor[n][1])
                ])

        loaded_sample.S = [x.copy() for x in S]
        loaded_sample.H = [x.copy() for x in H]
        loaded_sample.S_cond = S_cond.copy()
        loaded_sample.E_ground = E_ground.copy()

        loaded_sample.S_hybrid = S_hybrid.copy()
        loaded_sample.H_hybrid = H_hybrid.copy()

        loaded_sample.duration = duration

        loaded_sample.N = len(loaded_sample.E_ground)

        return loaded_sample

    # -------------------------------------------------------------------------
    # -------------------------- instance properties --------------------------
    # -------------------------------------------------------------------------

    def __init__(self, solver, CS_class, add_ref_state = True, hybridize = False):
        # Solver is an instance of ground_state_solver
        # CS_class is a class which inherits from CS_base
        self.solver = solver

        Sample_Basis.Sample_Basis_Correspondent.enter("Initialising a Sample Basis.")

        if CS_class not in CS_catalogue:
            Sample_Basis.Sample_Basis_Correspondent.error(f"Unknown CS class: '{CS_class}'.")

        self.CS_class = CS_class

        Sample_Basis.Sample_Basis_Correspondent.write(f"Coherent state class: '{self.CS_class}'.")

        self.M = self.solver.N_MO
        self.S_alpha = self.solver.S_alpha
        self.S_beta = self.solver.S_beta

        Sample_Basis.Sample_Basis_Correspondent.write(f"Hilbert space: {self.M} modes, ({self.S_alpha}, {self.S_beta}) electron particle numbers.")

        self.N = 0 # size of basis
        # The basis can be described in two ways: =
        #   1. As a (N, 2, ...) array of parameter tensors, where axis 0 determines basis vector and axis 1 determines spin
        #   2. As a list [[b_1^a, b_1^b], ...], where b_i^a/b is an instance of self.CS_class
        # Both shall be retrieved with methods get_z_tensor and get_basis, respectively
        self.basis = []

        # Calculated properties
        self.S = [] # S[a][b] = < a | b >
        self.H = [] # H[a][b] = < a | H | b >
        self.S_cond = [] # S_cond[n] = condition number of the overlap on the first n basis vectors
        self.E_ground = [] # E[n] = ground state energy restricted to the first n basis vectors

        self.hybridize = hybridize
        self.S_hybrid = [] # S_hybrid[i] = < CISD | basis[i] >
        self.H_hybrid = [] # H_hybrid[i] = < CISD | H | basis[i] >

        if self.hybridize:
            Sample_Basis.Sample_Basis_Correspondent.write("Sample basis hybridized with the LE state.")

        # If not stated otherwise, we populate the sample with the reference state
        if add_ref_state and not hybridize:
            z_ref_alpha = CS_catalogue[self.CS_class].null_state(self.M, self.S_alpha)
            z_ref_beta = CS_catalogue[self.CS_class].null_state(self.M, self.S_beta)

            self.add_basis_vector(
                basis_vector = [z_ref_alpha, z_ref_beta],
                self_E = self.solver.reference_state_energy,
                S_part = [],
                H_part = [],
                new_S_cond = np.linalg.cond(self.get_S([])),
                new_S_hybrid = None,
                new_E_hybrid = None
                )
            self.E_ground.append(self.solver.reference_state_energy)

            Sample_Basis.Sample_Basis_Correspondent.write("Sample basis automatically populated with the HF reference state.")

        # output trackers
        self.number_of_refinements = 0

        # Real-time timer
        self.duration = 0

        Sample_Basis.Sample_Basis_Correspondent.exit()

    def copy(self):
        res = Sample_Basis(self.solver, self.CS_class, add_ref_state = False, hybridize = self.hybridize)


        for n in range(self.N):
            res.basis.append([ CS_catalogue[res.CS_class](res.M, res.S_alpha, self.basis[n][0].z), CS_catalogue[res.CS_class](res.M, res.S_beta, self.basis[n][1].z) ])

        res.S = [x.copy() for x in self.S]
        res.H = [x.copy() for x in self.H]
        res.S_cond = self.S_cond.copy()
        res.E_ground = self.E_ground.copy()

        res.S_hybrid = self.S_hybrid.copy()
        res.H_hybrid = self.H_hybrid.copy()

        res.duration = self.duration

        res.N = self.N

        return res


    def activate_hybridization(self):
        # Used to retrospectively hybridize the energy results.
        # Note that retrospective hybridization does no redo the sampling,
        # which was LE-ignorant.
        if self.hybridize:
            Sample_Basis.Sample_Basis_Correspondent.warning('Attempting to retrospectively hybridize an already hybrid CS sample.')
            return

        self.hybridize = True

        sem_A = Sample_Basis.Sample_Basis_Correspondent.enter("Hybridizing sample", semaphored = True, label = 'hybrid', width = 28, tau_space = self.N, update_on_every_tick = True)

        for n in range(self.N):
            self.S_hybrid[n] = self.solver.LE_overlap(self.basis[n])
            self.H_hybrid[n] = self.solver.LE_H_overlap(self.basis[n])

            cur_S_matrix = self.get_S(trim = n + 1)
            cur_H_matrix = self.get_H(trim = n + 1)

            Sample_Basis.Sample_Basis_Correspondent.write("Behold")
            Sample_Basis.Sample_Basis_Correspondent.print_matrix(cur_S_matrix, "S")
            Sample_Basis.Sample_Basis_Correspondent.print_matrix(cur_H_matrix, "H")



            # update S_cond and E_ground
            self.S_cond[n] = np.linalg.cond(cur_S_matrix)
            self.E_ground[n] = lowest_eigenval_safe(cur_H_matrix, cur_S_matrix)
            Sample_Basis.Sample_Basis_Correspondent.write(f"S_cond = {self.S_cond[n]}")
            Sample_Basis.Sample_Basis_Correspondent.write(f"E_ground = {self.E_ground[n]}")

            Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(S_ID = sem_A)

        self.duration += Sample_Basis.Sample_Basis_Correspondent.exit()


    def add_basis_vector(self, basis_vector, self_E = None, S_part = None, H_part = None, new_S_cond = None, new_S_hybrid = None, new_E_hybrid = None):
        # basis_vector = [instance of CS_class, instance of CS_class]
        self.basis.append(basis_vector)

        # self_E = < b | H | b >
        # S_part[a] = < a | b > (length is previous value of N)
        # H_part[a] = < a | H | b > (length is previous value of N)
        # These can be left as None, but further calculations may be impossible
        # Note: we assume the basis vector is normalised

        self.S.append([])
        self.H.append([])

        # Add overlaps with existing basis vectors
        for a in range(self.N):
            self.S[a].append(S_part[a])
            self.S[self.N].append(np.conjugate(S_part[a]))
            self.H[a].append(H_part[a])
            self.H[self.N].append(np.conjugate(H_part[a]))
        # Now we add the self-energy to the corner of H
        self.S[self.N].append(1.0)
        self.H[self.N].append(self_E)

        self.S_cond.append(new_S_cond)
        self.S_hybrid.append(new_S_hybrid)
        self.H_hybrid.append(new_E_hybrid)

        self.N += 1

    def get_z_tensor(self):
        # Good for storing in files
        # If S_alpha != S_beta, this is inhomogeneous, so we store it as a list of lists of ndarrays
        z_tensor = []
        for n in range(self.N):
            z_tensor.append([self.basis[n][0].z, self.basis[n][1].z])
        return(z_tensor)

    def dump(self):
        res = {
            'CS_class' : self.CS_class,
            'hybridize' : self.hybridize,
            'z_tensor' : self.get_z_tensor(),
            'S' : self.S,
            'H' : self.H,
            'S_cond' : self.S_cond,
            'E_ground' : self.E_ground,
            'S_hybrid' : self.S_hybrid,
            'H_hybrid' : self.H_hybrid,
            'duration' : self.duration
            }
        return res

    def create_CS_state(self, Z_line):
        # creates a spin-pair of CS states of the specified class.

        if isinstance(Z_line[0], list) or isinstance(Z_line[0], np.ndarray) and len(Z_line) == 2:
            # The first dimension is the spin-subspace division
            return([CS_catalogue[self.CS_class](self.M, self.S_alpha, Z_line[0]), CS_catalogue[self.CS_class](self.M, self.S_beta, Z_line[1])])
        else:
            # Z is flat
            return([CS_catalogue[self.CS_class](self.M, self.S_alpha, Z_line[:self.solver.N_MO]), CS_catalogue[self.CS_class](self.M, self.S_beta, Z_line[self.solver.N_MO:])])

    # Matrix retrieval methods

    def get_S(self, aug_S = None, aug_S_hybrid = None, trim = None):
        if trim is None:
            N_max = self.N
        else:
            N_max = trim
        if N_max == 0:
            # Special case
            Sample_Basis.Sample_Basis_Correspondent.warning("Retrieving S matrix with zero CS elements included.")
            S_trim = np.empty( shape = (0, 0) )
        else:
            S_trim = np.array(self.S)[:N_max, :N_max]
        if self.hybridize:
            if aug_S is None:
                res = np.zeros((N_max + 1, N_max + 1), dtype = complex)
                res[1:, 1:] = S_trim
                res[0, 0] = 1.0 # < CISD | CIDS > = 1.0
                res[0, 1:] = self.S_hybrid[:N_max]
                res[1:, 0] = np.conjugate(self.S_hybrid[:N_max])
            else:
                res = np.zeros((N_max + 2, N_max + 2), dtype = complex)
                res[1:N_max + 1, 1:N_max + 1] = S_trim
                res[0, 0] = 1.0 # < CISD | CIDS > = 1.0
                res[0, 1:N_max + 1] = self.S_hybrid[:N_max]
                res[1:N_max + 1, 0] = np.conjugate(self.S_hybrid[:N_max])
                # aug
                res[0, N_max + 1] = aug_S_hybrid
                res[N_max + 1, 0] = np.conjugate(aug_S_hybrid)
                res[1:N_max + 1, N_max + 1] = aug_S[:N_max]
                res[N_max + 1, 1:N_max + 1] = np.conjugate(aug_S[:N_max])
                res[N_max + 1, N_max + 1] = 1.0
        else:
            if aug_S is None:
                res = np.array(S_trim)
            else:
                res = np.zeros((N_max + 1, N_max + 1), dtype = complex)
                res[:N_max, :N_max] = S_trim
                res[N_max, N_max] = 1.0
                res[:N_max, N_max] = aug_S[:N_max]
                res[N_max, :N_max] = np.conjugate(aug_S[:N_max])
        return res

    def get_H(self, aug_E = None, aug_H = None, aug_E_hybrid = None, trim = None):
        if trim is None:
            N_max = self.N
        else:
            N_max = trim
        if N_max == 0:
            # Special case
            H_trim = np.empty( shape = (0, 0) )
        else:
            H_trim = np.array(self.H)[:N_max, :N_max]
        if self.hybridize:
            if aug_E is None:
                res = np.zeros((N_max + 1, N_max + 1), dtype = complex)
                res[1:, 1:] = H_trim
                res[0, 0] = self.solver.LE_sol['E'] # TODO store this in case LE sol changes? Should always be CISD i guess...
                res[0, 1:] = self.H_hybrid[:N_max]
                res[1:, 0] = np.conjugate(self.H_hybrid[:N_max])
            else:
                res = np.zeros((N_max + 2, N_max + 2), dtype = complex)
                res[1:N_max + 1, 1:N_max + 1] = H_trim
                res[0, 0] = self.solver.LE_sol['E']
                res[0, 1:N_max + 1] = self.H_hybrid[:N_max]
                res[1:N_max + 1, 0] = np.conjugate(self.H_hybrid[:N_max])
                # aug
                res[0, N_max + 1] = aug_E_hybrid
                res[N_max + 1, 0] = np.conjugate(aug_E_hybrid)
                res[1:N_max + 1, N_max + 1] = aug_H[:N_max]
                res[N_max + 1, 1:N_max + 1] = np.conjugate(aug_H[:N_max])
                res[N_max + 1, N_max + 1] = aug_E
        else:
            if aug_E is None:
                res = np.array(H_trim)
            else:
                res = np.zeros((N_max + 1, N_max + 1), dtype = complex)
                res[:N_max, :N_max] = H_trim
                res[N_max, N_max] = aug_E
                res[:N_max, N_max] = aug_H[:N_max]
                res[N_max, :N_max] = np.conjugate(aug_H[:N_max])
        return res

    def get_min_ground_state(self):
        # returns a value which is supposed to be improved upon
        if self.N > 0:
            return self.E_ground[self.N - 1]
        # Empty sample
        return self.solver.reference_state_energy

    def get_S_inv(self):
        if self.N > 0:
            return np.linalg.inv(self.S)
        # Empty sample
        return np.zeros((0, 0), dtype = complex)

    def get_E_ground_update(self, aug_S, aug_E, aug_H, aug_S_hybrid = None, aug_E_hybrid = None):
        return lowest_eigenval_safe(self.get_H(aug_E, aug_H, aug_E_hybrid), self.get_S(aug_S, aug_S_hybrid))


    # Some more interesting methods, which may use the solver object and its methods

    """def add_best_of_subsample(self, subsample, max_cond = 1e8, update_semaphor = False, semaphor_offset = None, condition = 'H', reject_high_overlap = False):
        # Selects one vector from subsample which minimises ground state energy
        # when added to the sample
        # subsample can either be a list of basis vectors or a z tensor ndarray
        # condition is either H or S; the candidate which lowers the eigenvalue of the condition matrix the most is selected


        if update_semaphor and semaphor_offset is None:
            # we assume that every step has the same sized subsample
            if condition == "H":
                semaphor_offset = len(subsample) * ((self.N + 1) * self.N / 2.0 - 1) + 1
            if condition == "S":
                semaphor_offset = (self.N + 1) * self.N / 2.0

        aug_S = np.zeros((self.N + 1, self.N + 1), dtype=complex)
        aug_H = np.zeros((self.N + 1, self.N + 1), dtype=complex)

        aug_S[:self.N, :self.N] = self.S
        aug_H[:self.N, :self.N] = self.H

        min_ground_state = self.E_ground[self.N - 1]
        best_addition = None
        best_self_E = None
        best_S_part = None
        best_H_part = None
        best_addition_proj = 1.0

        S_inv = np.linalg.inv(self.S)
        new_overlaps = np.zeros(self.N, dtype = complex)

        do_we_create_samples = isinstance(subsample, np.ndarray)

        if condition == "H":

            for i in range(len(subsample)):
                if do_we_create_samples:
                    # We have to actually create the thing
                    candidate = [self.CS_class(self.M, self.S_alpha, subsample[i][0]), self.CS_class(self.M, self.S_beta, subsample[i][1])]
                else:
                    candidate = subsample[i]
                # We augment the overlap matrix
                for a in range(self.N):
                    aug_S[a][self.N] = self.basis[a][0].norm_overlap(candidate[0]) * self.basis[a][1].norm_overlap(candidate[1])
                    aug_S[self.N][a] = np.conjugate(aug_S[a][self.N])
                aug_S[self.N][self.N] = 1.0

                if reject_high_overlap:
                    candidate_proj = np.dot(np.conjugate(aug_S[:self.N,self.N]), S_inv @ aug_S[:self.N,self.N])
                    if candidate_proj > best_addition_proj:
                        # We reject this state without calculating the new min E because it is not orthogonal enough
                        if update_semaphor:
                            Sample_Basis.Sample_Basis_Correspondent.update_semaphor_event(semaphor_offset + (i + 1) * (self.N + 1))
                        continue

                # We augment the Hamiltonian matrix
                for a in range(self.N):
                    aug_H[a][self.N] = self.solver.H_overlap(self.basis[a], candidate)

                    if update_semaphor:
                        Sample_Basis.Sample_Basis_Correspondent.update_semaphor_event(semaphor_offset + i * (self.N + 1) + a + 1)

                    aug_H[self.N][a] = np.conjugate(aug_H[a][self.N])
                aug_H[self.N][self.N] = self.solver.H_overlap(candidate, candidate)

                if update_semaphor:
                    Sample_Basis.Sample_Basis_Correspondent.update_semaphor_event(semaphor_offset + (i + 1) * (self.N + 1))

                # If candidate is (almost) linearly dependent on old basis, the
                # process breaks down. We firstly condition the sampling based
                # on the condition number of the overlap matrix

                # Now we find the new ground state energy
                energy_levels, _ = sp.linalg.eigh(aug_H, aug_S)
                ground_state_index = np.argmin(energy_levels)
                candidate_E_ground = energy_levels[ground_state_index]
                #assert candidate_E_ground <= self.E_ground[self.N - 1] # By Cauchy interlacing theorem
                #TODO this assertion fails due to high noise for poorly conditioned samples. Solve this!

                if candidate_E_ground < min_ground_state:
                    # This is the best so far
                    min_ground_state = candidate_E_ground
                    best_addition = candidate
                    best_self_E = aug_H[self.N][self.N]
                    best_S_part = aug_S[:,self.N].copy()
                    best_H_part = aug_H[:,self.N].copy()
                    if reject_high_overlap:
                        best_addition_proj = candidate_proj

        if condition == "S":

            smallest_proj = 1.0
            smallest_proj_i = -1

            for i in range(len(subsample)):
                if do_we_create_samples:
                    # We have to actually create the thing
                    candidate = [self.CS_class(self.M, self.S_alpha, subsample[i][0]), self.CS_class(self.M, self.S_beta, subsample[i][1])]
                else:
                    candidate = subsample[i]
                # We find the norm squared of the projection onto the existing sample

                for a in range(self.N):
                    new_overlaps[a] = self.basis[a][0].norm_overlap(candidate[0]) * self.basis[a][1].norm_overlap(candidate[1])

                new_proj = np.dot(np.conjugate(new_overlaps), S_inv @ new_overlaps)

                if new_proj < smallest_proj:
                    smallest_proj = new_proj
                    smallest_proj_i = i
                    best_S_part = np.array(new_overlaps)

            # Now we calculate the H_part
            if do_we_create_samples:
                best_addition = [self.CS_class(self.M, self.S_alpha, subsample[smallest_proj_i][0]), self.CS_class(self.M, self.S_beta, subsample[smallest_proj_i][1])]
            else:
                best_addition = subsample[smallest_proj_i]
            best_H_part = np.zeros(self.N, dtype = complex)
            for a in range(self.N):
                best_H_part[a] = self.solver.H_overlap(self.basis[a], best_addition)
                if update_semaphor:
                    Sample_Basis.Sample_Basis_Correspondent.update_semaphor_event(semaphor_offset + a + 1)
            best_self_E = aug_H[self.N][self.N] = self.solver.H_overlap(best_addition, best_addition)
            if update_semaphor:
                Sample_Basis.Sample_Basis_Correspondent.update_semaphor_event(semaphor_offset + self.N + 1)


        # We now formally add the best candidate to state properties
        self.add_basis_vector(best_addition, best_self_E, S_part = best_S_part, H_part = best_H_part)

        self.S_cond.append(np.linalg.cond(self.S))
        self.E_ground.append(min_ground_state)"""

    # ------------------ Candidate selection / conditioning -------------------

    # GENERAL STRUCTURED COMPARISON
    #   FEASIBILITY: A state is FEASIBLE iff the augmented overlap matrix cond.
    #                number doesn't exceed some parameter max_cond.
    # General comparison works like so:
    #   1. If only one of the two candidates is feasible, that candidate wins.
    #   2. If both are feasible, the candidate associated with a lower ground
    #      state energy value wins.
    #   3. If both are infeasible, the ground state energy calculation may be
    #      misleading. The less ill-conditioned candidate wins. This also helps
    #      expanding the span of the basis, possibly beating late plateaus.
    def is_better(self, E_new, c_new, E_best, c_best, max_cond):
        # E_new is new candidate's g.s. energy
        # c_new is new candidate's augmented condition number
        # E_best, c_best are that for the currently stored best candidate.
        # max_cond is the
        new_ok, best_ok = c_new <= max_cond, c_best <= max_cond
        if new_ok != best_ok:
            return(new_ok)
        if new_ok:
            return(E_new < E_best)
        return(c_new < c_best)

    # SMOOTH HEURISTIC
    # An alternative approach, we do not need an arbitrary max_cond or a
    # max_tries value. We define a function which combines both g.s. E value
    # and S cond number into one score scalar. The candidate minimising this
    # score wins.
    # The score is based on the error on the machine calculation of the energy
    # eigenvalue. For an almost linearly dependent sample, the error is high,
    # and thus a small energy eigenvalue is less meaningful.
    def score(self, E, cond, k = 10.0):
        # k is a safety parameter.
        # E has a general offset. We get rid of that by subtracting the ref
        # state energy.
        E_no_offset = E - self.E_ground[0]
        return(E_no_offset + k * EPS * cond * abs(E_no_offset)) # The lower the score, the better.

    def add_best_of_subsample(self, sampler_inst, min_tries = 1, max_tries = 0, max_cond = 1e8, heur = "struct", reject_high_overlap = False, S_ID = None):
        # Selects one vector from subsample which minimises ground state energy
        # when added to the sample
        # subsample can either be a list of basis vectors or a z tensor ndarray
        # heur describes how we compare the candidates.

        if max_tries == 0:
            # default
            max_tries = 10 * min_tries

        aug_S = np.zeros(self.N, dtype=complex) # [i] = < basis[i] | candidate >
        aug_H = np.zeros(self.N, dtype=complex) # [i] = < basis[i] | H | candidate >
        aug_E = None # < candidate | H | candidate >
        aug_S_hybrid = None # < CISD | candidate >
        aug_E_hybrid = None # < CISD | H | candidate >

        min_ground_state = self.get_min_ground_state()
        best_addition = None
        best_self_E = None
        best_S_part = None
        best_H_part = None
        best_S_hybrid = None
        best_E_hybrid = None
        best_addition_proj = 1.0
        best_S_cond = None

        S_inv = self.get_S_inv()
        new_overlaps = np.zeros(self.N, dtype = complex)

        def accept_candidate(candidate, candidate_E_ground, candidate_cond, candidate_proj):
            nonlocal min_ground_state
            nonlocal best_addition
            nonlocal best_self_E
            nonlocal best_S_part
            nonlocal best_H_part
            nonlocal best_S_hybrid
            nonlocal best_E_hybrid
            nonlocal best_addition_proj
            nonlocal best_S_cond

            # If candidate_E_ground is None, we are accepting an infeasible candidate. This means we do not calculate the energy; if it is None at the end, we calculate the energy for the selected infeasible candidate.
            # An infeasible candidate can never beat a feasible candidate, so once E_ground is calculated, it will never become None again

            best_addition = candidate
            best_S_cond = candidate_cond
            if reject_high_overlap:
                best_addition_proj = candidate_proj
            best_S_part = aug_S.copy()
            best_S_hybrid = aug_S_hybrid
            if candidate_E_ground is None:
                min_ground_state = None
            else:
                min_ground_state = candidate_E_ground
                best_self_E = aug_E
                best_H_part = aug_H.copy()
                best_E_hybrid = aug_E_hybrid


        # We create a sub-semaphor here
        S_local_ID = Sample_Basis.Sample_Basis_Correspondent.enter(f"Adding vector no. {self.N + 1}", semaphored = True, label = f'V {self.N + 1}', tau_space = min_tries * (self.N + 1))


        # We always consider the first sample as a potential best sample
        candidate = self.create_CS_state(sampler_inst.get_sample())
        for a in range(self.N):
            aug_S[a] = self.basis[a][0].norm_overlap(candidate[0]) * self.basis[a][1].norm_overlap(candidate[1])
        if self.hybridize:
            aug_S_hybrid = self.solver.LE_overlap(candidate)

        for a in range(self.N):
            aug_H[a] = self.solver.H_overlap(self.basis[a], candidate)

            if S_ID is not None:
                Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(S_ID = S_ID)
            Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(S_ID = S_local_ID)

        aug_E = self.solver.H_overlap(candidate, candidate).real
        if self.hybridize:
            aug_E_hybrid = self.solver.LE_H_overlap(candidate)

        if S_ID is not None:
            Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(S_ID = S_ID)
        Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(S_ID = S_local_ID)

        # Now we find the new ground state energy
        candidate_E_ground = self.get_E_ground_update(aug_S, aug_E, aug_H, aug_S_hybrid, aug_E_hybrid)

        accept_candidate(candidate, candidate_E_ground, np.linalg.cond(self.get_S(aug_S, aug_S_hybrid)), np.dot(np.conjugate(aug_S), S_inv @ aug_S))

        N_tries = 0 # Number of attempts. We won't terminate until at least min_tries.

        def semaphor_record_work(dtau = 1):
            if N_tries < min_tries:
                Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(dtau, S_ID = S_local_ID)
            else:
                Sample_Basis.Sample_Basis_Correspondent.semaphor_overtime(dtau, S_ID = S_local_ID)
            if S_ID is not None:
                if N_tries < min_tries:
                    Sample_Basis.Sample_Basis_Correspondent.semaphor_progress(dtau, S_ID = S_ID)
                else:
                    Sample_Basis.Sample_Basis_Correspondent.semaphor_overtime(dtau, S_ID = S_ID)


        while(N_tries < min_tries or (best_S_cond > max_cond and N_tries < max_tries)):
            N_tries += 1
            candidate = self.create_CS_state(sampler_inst.get_sample())

            if heur == "struct":
                # We augment the overlap matrix
                for a in range(self.N):
                    aug_S[a] = self.basis[a][0].norm_overlap(candidate[0]) * self.basis[a][1].norm_overlap(candidate[1])
                if self.hybridize:
                    aug_S_hybrid = self.solver.LE_overlap(candidate)

                candidate_proj = None
                """if reject_high_overlap:
                    candidate_proj = np.dot(np.conjugate(aug_S), S_inv @ aug_S)
                    if candidate_proj > best_addition_proj:
                        # We reject this state without calculating the new min E because it is not orthogonal enough
                        if update_semaphor:
                            Sample_Basis.Sample_Basis_Correspondent.update_semaphor_event(semaphor_offset + (min(N_tries, min_tries) + 1) * (self.N + 1))
                        continue"""

                candidate_cond = np.linalg.cond(self.get_S(aug_S, aug_S_hybrid))
                if not np.isfinite(candidate_cond):
                    candidate_cond = np.inf

                candidate_feasible = candidate_cond <= max_cond
                best_feasible = best_S_cond <= max_cond

                if not candidate_feasible:
                    semaphor_record_work(self.N + 1)

                    if best_feasible or candidate_cond >= best_S_cond:
                        # cannot win: reject
                        continue
                    # infeasible candidate wins
                    accept_candidate(candidate, None, candidate_cond, candidate_proj)
                    continue

                # candidate is feasible. We calculate the new H matrix

                # We augment the Hamiltonian matrix
                for a in range(self.N):
                    aug_H[a] = self.solver.H_overlap(self.basis[a], candidate)

                    semaphor_record_work()

                aug_E = self.solver.H_overlap(candidate, candidate).real
                if self.hybridize:
                    aug_E_hybrid = self.solver.LE_H_overlap(candidate)

                semaphor_record_work()

                # Now we find the new ground state energy
                candidate_E_ground = self.get_E_ground_update(aug_S, aug_E, aug_H, aug_S_hybrid, aug_E_hybrid)
                #assert candidate_E_ground <= self.E_ground[self.N - 1] # By Cauchy interlacing theorem

                if (not best_feasible):
                    # Candidate is feasible and best is infeasible. We must accept.
                    accept_candidate(candidate, candidate_E_ground, candidate_cond, candidate_proj)
                    continue

                if candidate_E_ground < min_ground_state:
                    # Both feasible, new has better energy
                    accept_candidate(candidate, candidate_E_ground, candidate_cond, candidate_proj)

            elif heur == "score":
                for a in range(self.N):
                    aug_S[a] = self.basis[a][0].norm_overlap(candidate[0]) * self.basis[a][1].norm_overlap(candidate[1])
                if self.hybridize:
                    aug_S_hybrid = self.solver.LE_overlap(candidate)

                candidate_cond = np.linalg.cond(self.get_S(aug_S, aug_S_hybrid))
                if not np.isfinite(candidate_cond):
                    # infinite condition number = reject
                    semaphor_record_work(self.N + 1)
                    continue

                # We augment the Hamiltonian matrix
                for a in range(self.N):
                    aug_H[a] = self.solver.H_overlap(self.basis[a], candidate)

                    semaphor_record_work()

                aug_E = self.solver.H_overlap(candidate, candidate).real
                if self.hybridize:
                    aug_E_hybrid = self.solver.LE_H_overlap(candidate)

                semaphor_record_work()

                candidate_E_ground = self.get_E_ground_update(aug_S, aug_E, aug_H, aug_S_hybrid, aug_E_hybrid)

                if self.score(candidate_E_ground, candidate_cond) < self.score(min_ground_state, best_S_cond):
                    accept_candidate(candidate, candidate_E_ground, candidate_cond, None)

            elif heur == "S":
                raise Exception("No!")


        if best_S_cond > max_cond:
            # We exited the loop because we reached a hard cap on max tries. The current candidate is infeasible. We calculate its energy.
            Sample_Basis.Sample_Basis_Correspondent.warning(f"Sampler exited sampling due to hard cap on max tries reached. Current condition number: {best_S_cond} (> {max_cond})")

            if min_ground_state is None:
                aug_S = best_S_part
                aug_S_hybrid = best_S_hybrid

                for a in range(self.N):
                    aug_H[a] = self.solver.H_overlap(self.basis[a], best_addition)
                aug_E = self.solver.H_overlap(best_addition, best_addition).real
                if self.hybridize:
                    aug_E_hybrid = self.solver.LE_H_overlap(candidate)

                candidate_E_ground = self.get_E_ground_update(aug_S, aug_E, aug_H, aug_S_hybrid, aug_E_hybrid)

                min_ground_state = candidate_E_ground
                best_self_E = aug_E
                best_H_part = aug_H.copy()
                best_E_hybrid = aug_E_hybrid

        self.duration += Sample_Basis.Sample_Basis_Correspondent.exit()

        # We now formally add the best candidate to state properties
        self.add_basis_vector(best_addition, best_self_E, S_part = best_S_part, H_part = best_H_part, new_S_cond = best_S_cond, new_S_hybrid = best_S_hybrid, new_E_hybrid = best_E_hybrid)

        self.E_ground.append(min_ground_state)

    """def refine(self, subsample, min_orth = 1e-6):

        def red_i(i, k):
            # i is the removed candidate
            # k is the reduced index of another basis vector
            if k < i:
                return(k)
            return(k + 1)

        do_we_create_samples = isinstance(subsample[0], np.ndarray)

        min_ground_state = self.E_ground[self.N] # current best E_g

        # Now for each sample element we check the candidates
        for i in range(self.N):
            # We are trying to replace state i here

            # We build the inverted partial S
            cur_S_part = np.delete(np.delete(self.S, i, 1), i, 0)
            S_part_inv = np.linalg.inv(cur_S_part)

            candidate_E_vals = np.zeros(len(subsample[0]))

            for j in range(len(subsample[0])):
                if do_we_create_samples:
                    # We have to actually create the thing
                    candidate = [self.CS_class(self.M, self.S_alpha, subsample[i][j][0]), self.CS_class(self.M, self.S_beta, subsample[i][j][1])]
                else:
                    candidate = subsample[i][j]

                # We check whether orthogonal enough
                S_cur = np.zeros(self.N - 1, dtype = complex)
                for k in range(self.N - 1):
                    S_cur[k] = self.basis[red_i(i, k)][0].norm_overlap(candidate[0]) * self.basis[red_i(i, k)][1].norm_overlap(candidate[1])
                orth = 1.0 - np.conjugate(S_cur.T) @ S_part_inv @ S_cur

                if orth < min_orth:
                    continue
                    # TODO raise some counter here

                new_S = np.ndarray(self.S)
                for k in range(self.N - 1):
                    new_S[red_i(i, k)][i] = S_cur[k]
                    new_S[i][red_i(i, k)] = np.conjugate(S_cur[k])
                new_S[i][i] = 1.0

                # Orthogonal enough. Let's see the H effect.
                new_H = np.ndarray(self.H)
                for k in range(self.N - 1):
                    new_H[red_i(i, k)][i] = self.solver.H_overlap(self.basis[red_i(i, k)], candidate)
                    new_H[i][red_i(i, k)] = np.conjugate(new_H[red_i(i, k)][i])
                new_H[i][i] = self.solver.H_overlap(candidate, candidate)

                energy_levels, _ = sp.linalg.eigh(new_H, new_S)
                ground_state_index = np.argmin(energy_levels)
                candidate_E_vals[j] = energy_levels[ground_state_index]

            best_candidate_i = np.argmin(candidate_E_vals)
            best_candidate_E = candidate_E_vals[best_candidate_i]

            if best_candidate_E < min_ground_state:
                # We accept the improvement
                if do_we_create_samples:
                    # We have to actually create the thing
                    self.basis[i] = [self.CS_class(self.M, self.S_alpha, subsample[i][best_candidate_i][0]), self.CS_class(self.M, self.S_beta, subsample[i][best_candidate_i][1])]
                else:
                    self.basis[i] = subsample[i][best_candidate_i]
                self.H = #TODO
    """

    # -------------------------- Refinement methods ---------------------------
    # Two refinement strategies:
    #   -replace
    #   -delete
    # Two ways to trigger refinement:
    #   -regularly (i.e. every N_ref basis vectors...)
    #   -when a condition is met:
    #      -Whenever the condition number exceeds some threshold (constant or basis-size dependent)
    #      -Whenever the sampling process fails to find a feasible candidate
    #      -Whenever there exists a basis state which is ripe enough for refinement
    #         -If its projection into the remaining basis sample exceeds some value
    #         -If its presence lowers the ground state energy by a sufficiently small amount

    def refine_replace(self, sampler_inst, min_tries = 1, max_tries = 100, max_cond = 1e8, heur = "struct", S_ID = None):
        pass

    # -------------------------- Relaxation methods ---------------------------
    # Relaxation means we alter the sampling parameters mid-sampling process to
    # widen its reach in z-parameter space.
    # For MNDs, this can happen in multiple ways:
    #   -Increase variances, keep correlations constant (increases covariances)
    #   -Increase variances, keep covariances constant (weakens correlation)
    #   -Lower covariances, keep variances constant (weakens correlation)


