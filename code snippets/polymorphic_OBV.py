# -----------------------------------------------------------------------------
# --------------------------------- class OBV ---------------------------------
# -----------------------------------------------------------------------------
# A helpful class which translates between the many representations of the full
# occupancy basis vectors.
#
# Note that this is specifically for the fermionic full occupancy basis with a
# fixed mode and spin-specific particle number, with two spin subspaces.
#
# The vector can be initialised from whichever representation. Other
# representations are evaluated lazily when requested

import numpy as np

from project_management_utils.Correspondent import Correspondent

class OBV():

    # -------------------------------------------------------------------------
    # --------------------------- class properties ----------------------------
    # -------------------------------------------------------------------------

    # ------------------------------ properties -------------------------------

    # List of representations
    representations = {
            'occ' : {
                'label' : 'Occupancy vector',
                'desc' : 'A tuple of vectors (m_a, m_b) such that m_a/b has length M and sums up to S_a/b. m_a/b[i] = 0 or 1 and is equal to the occupancy of the i-th mode in the spin-a/b subspace.',
                'typecheck' : lambda x : isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], list) and isinstance(x[1], list),
                'dimcheck' : lambda x, M, S_a, S_b : len(x[0]) == M and sum(x[0]) == S_a and len(x[1]) == M and sum(x[1]) == S_b,
                'infer_from' : ['flatocc', 'exc']
                },
            'flatocc' : {
                'label' : 'Flat occupancy vector',
                'desc' : 'A single vector of length 2M, such that its first M components describe the occupancies of the spin-a subspace and the latter M components describe the occupancies of the spin-b subspace.',
                'typecheck' : lambda x : isinstance(x, list),
                'dimcheck' : lambda x, M, S_a, S_b : len(x) == 2 * M and sum(x[:M]) == S_a and sum(x[M:]) == S_b,
                'infer_from' : ['occ', 'exc']
            },
            'exc' : {
                'label' : 'Excitation vector',
                'desc' : 'A 2x2xn_a/b tuple of tuples of tuples ((P_a, Q_a), (P_b, Q_b)), where P_a/b lists de-occupied orbitals in the spin-a/b subspace and Q_a/b lists the occupied virtual orbitals in the spin-a/b subspace. The initially occupied orbitals are indexed 0 ... S_a/b - 1; the virtual orbitals are indexed 0 ... M - S_a/b - 1.',
                'typecheck' : lambda x : isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], tuple) and len(x[0]) == 2 and isinstance(x[0][0], tuple) and isinstance(x[0][1], tuple) and isinstance(x[1], tuple) and len(x[1]) == 2 and isinstance(x[1][0], tuple) and isinstance(x[1][1], tuple),
                'dimcheck' : lambda x, M, S_a, S_b : len(x[0][0]) == len(x[0][1]) and len(x[1][0]) == len(x[1][1]),
                'infer_from' : ['occ', 'flatocc']
                }
        }

    OBV_C = Correspondent({"ID" : f"OBV", "label" : f"OBV", "color" : ("white", False)})

    # -------------------------------- methods --------------------------------

    # HF state methods

    @staticmethod
    def get_HF_state(M, S_a, S_b = None, rep = 'occ'):
        if rep == 'occ':
            return ([1] * S_a + [0] * (M - S_a), [1] * S_b + [0] * (M - S_b))
        elif rep == 'flatocc':
            return [1] * S_a + [0] * (M - S_a) + [1] * S_b + [0] * (M - S_b)
        return None

    # CISD methods

    @classmethod
    def get_CISD(M, S_a, S_b = None):
        if S_b is None:
            S_b = S_a

    # -------------------------------------------------------------------------
    # -------------------------- instance properties --------------------------
    # -------------------------------------------------------------------------

    def __init__(self, M, S_a, S_b, init_obj, init_obj_rep):

        if init_obj_rep not in OBV.representations:
            OBV.OBV_C.error(f"Unknown occupancy basis vector representation: '{init_obj_rep}'.")
        if not OBV.representations[init_obj_rep]['typecheck'](init_obj):
            OBV.OBV_C.error(f"Initialisation object {init_obj} is of the wrong type.")

        self.M = M
        self.S_a = S_a
        self.S_b = S_b
        self.S = (S_a, S_b)

        if not OBV.representations[init_obj_rep]['dimcheck'](init_obj, M, S_a, S_b):
            OBV.OBV_C.error(f"Initialisation object has the wrong shape for {M} orbitals and {S_a}/{S_b} electrons per spin subspace.")

        # Checklist of which representations were evaluated for this instance.
        self.r = {x : None for x in OBV.representations} # Actual values of the representations
        self.r[init_obj_rep] = init_obj

    # Representation initialisation

    def get_r(self, rep):
        # Retrieves a particular representation of the OBV with lazy evaluation
        if rep not in OBV.representations:
            OBV.OBV_C.error(f"Unknown occupancy basis vector representation: '{rep}'.")
        if self.r[rep] is None:
            return self._infer_r(rep)
        return self.r[rep]

    def _infer_r(self, rep):
        # Infers the requested representation from some other known rep value
        if self.r[rep] is not None:
            return self.r[rep]

        for preferred_rep in OBV.representations[rep]['infer_from']:
            if self.r[preferred_rep] is not None:
                return self._infer_r_from_rep(self, rep, preferred_rep)

        OBV.OBV_C.error(f"Inferring failed for rep {rep}. No possible source rep value initialised.")

    def _infer_r_from_rep(self, target_rep, known_rep):
        # This also assigns the derived rep val to self
        new_obj = None
        old_obj = self.r[known_rep]
        if target_rep == 'occ':
            if known_rep == 'flatocc':
                new_obj = (old_obj[:self.M], old_obj[self.M:])
            elif known_rep == 'exc':
                new_obj = OBV.get_HF_state(self.M, self.S_a, self.S_b, 'occ')
                for s in [0, 1]:
                    for i_s in range(len(old_obj[s][0])):
                        new_obj[s][old_obj[s][0][i_s]] = 0
                        new_obj[s][old_obj[s][1][i_s] + self.S[s]] = 1
        elif target_rep == 'flatocc':
            if known_rep == 'occ':
                new_obj = old_obj[0] + old_obj[1]
            elif known_rep == 'exc':
                new_obj = OBV.get_HF_state(self.M, self.S_a, self.S_b, 'flatocc')
                for s in [0, 1]:
                    for i_s in range(len(old_obj[s][0])):
                        new_obj[s * self.M + old_obj[s][0][i_s]] = 0
                        new_obj[s * self.M + old_obj[s][1][i_s] + self.S[s]] = 1
        elif target_rep == 'exc':
            if known_rep == 'occ':
                P = [[], []]
                Q = [[], []]
                for s in [0, 1]:
                    for i_s in range(self.S[s]):
                        if old_obj[s][i_s] == 0:
                            P[s].append(i_s)
                    for i_s in range(self.S[s], self.M):
                        if old_obj[s][i_s] == 1:
                            Q[s].append(i_s - self.S[s])
                new_obj = ((tuple(P[0]), tuple(Q[0])), (tuple(P[1]), tuple(Q[1])))
            elif known_rep == 'flatocc':
                P = [[], []]
                Q = [[], []]
                for s in [0, 1]:
                    for i_s in range(self.S[s]):
                        if old_obj[s * self.M + i_s] == 0:
                            P[s].append(i_s)
                    for i_s in range(self.S[s], self.M):
                        if old_obj[s * self.M + i_s] == 1:
                            Q[s].append(i_s - self.S[s])
                new_obj = ((tuple(P[0]), tuple(Q[0])), (tuple(P[1]), tuple(Q[1])))

        if new_obj is None:
            OBV.OBV_C.error(f"Inferring failed. Target rep: {target_rep}. Known rep: {known_rep}.")

        # We assume that a valid known_rep value must result in a valid target_rep value

        self.r[target_rep] = new_obj
        return new_obj


