# -----------------------------------------------------------------------------
# --------------------------------- class OBV ---------------------------------
# -----------------------------------------------------------------------------
# A helpful class which translates between the many representations of the full
# occupancy basis vectors.
#
# Note that this is specifically for the fermionic full occupancy basis with a
# fixed mode and spin-specific particle number, with two spin subspaces.
#
# The canonical representation is that of spin-a/b occupancy lists. Other
# representations are calculated on the fly when requested.
#
# The vector can be initialised from whichever representation.
#
# By convention, a vanishing vector is represented by self.occ = None.

import numpy as np

import functions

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
                'desc' : 'A tuple of tuples (m_a, m_b) such that m_a/b has length M and sums up to S_a/b. m_a/b[i] = 0 or 1 and is equal to the occupancy of the i-th mode in the spin-a/b subspace.',
                'typecheck' : lambda x : isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], tuple) and isinstance(x[1], tuple),
                'dimcheck' : lambda x, M, S_a, S_b : len(x[0]) == M and sum(x[0]) == S_a and len(x[1]) == M and sum(x[1]) == S_b,
                'infer_from' : ['flatocc', 'occlist', 'exc']
                },
            'occlist' : {
                'label' : 'Occupancy vector (list)',
                'desc' : 'A tuple of lists (m_a, m_b) such that m_a/b has length M and sums up to S_a/b. m_a/b[i] = 0 or 1 and is equal to the occupancy of the i-th mode in the spin-a/b subspace.',
                'typecheck' : lambda x : isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], list) and isinstance(x[1], list),
                'dimcheck' : lambda x, M, S_a, S_b : len(x[0]) == M and sum(x[0]) == S_a and len(x[1]) == M and sum(x[1]) == S_b,
                'infer_from' : ['occ', 'flatocc', 'exc']
                },
            'flatocc' : {
                'label' : 'Flat occupancy vector',
                'desc' : 'A single vector of length 2M, such that its first M components describe the occupancies of the spin-a subspace and the latter M components describe the occupancies of the spin-b subspace.',
                'typecheck' : lambda x : isinstance(x, list),
                'dimcheck' : lambda x, M, S_a, S_b : len(x) == 2 * M and sum(x[:M]) == S_a and sum(x[M:]) == S_b,
                'infer_from' : ['occ', 'occlist', 'exc']
            },
            'exc' : {
                'label' : 'Excitation vector',
                'desc' : 'A 2x2xn_a/b tuple of tuples of tuples ((P_a, Q_a), (P_b, Q_b)), where P_a/b lists de-occupied orbitals in the spin-a/b subspace and Q_a/b lists the occupied virtual orbitals in the spin-a/b subspace. The initially occupied orbitals are indexed 0 ... S_a/b - 1; the virtual orbitals are indexed 0 ... M - S_a/b - 1.',
                'typecheck' : lambda x : isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], tuple) and len(x[0]) == 2 and isinstance(x[0][0], tuple) and isinstance(x[0][1], tuple) and isinstance(x[1], tuple) and len(x[1]) == 2 and isinstance(x[1][0], tuple) and isinstance(x[1][1], tuple),
                'dimcheck' : lambda x, M, S_a, S_b : len(x[0][0]) == len(x[0][1]) and len(x[1][0]) == len(x[1][1]),
                'infer_from' : ['occlist', 'occ', 'flatocc']
                }
        }

    OBV_C = Correspondent({"ID" : f"OBV", "label" : f"OBV", "color" : ("white", False)})

    # -------------------------------- methods --------------------------------

    # HF state methods

    @staticmethod
    def get_HF_state(M, S_a, S_b = None, rep = 'occ'):
        if rep == 'occ':
            return ((1,) * S_a + (0,) * (M - S_a), (1,) * S_b + (0,) * (M - S_b))
        elif rep == 'occlist':
            return ([1] * S_a + [0] * (M - S_a), [1] * S_b + [0] * (M - S_b))
        elif rep == 'flatocc':
            return (1,) * S_a + (0,) * (M - S_a) + (1,) * S_b + (0,) * (M - S_b)
        return None

    # CISD methods

    @classmethod
    def get_CISD(M, S_a, S_b = None):
        if S_b is None:
            S_b = S_a

    # -------------------------------------------------------------------------
    # -------------------------- instance properties --------------------------
    # -------------------------------------------------------------------------

    def __init__(self, init_obj, **kwargs):

        # init_obj can be one of the following:
        #   -a particular representation of the OBV. Required kwargs:
        #      'rep' [str, def 'occ'] : what representation is init_obj in.
        #      'M' [int] : total number of orbitals per spin-subspace
        #      'S' [tuple] : particle numbers (S_a, S_b) per spin subspace
        #   -another instance of OBV. Required kwargs:
        #      'c' / 'a' : tuples of lists of creation/annihilation operators
        #      acting on this vector. By convention, the resulting vector is
        #      equal to
        #        c_1 ... c_x a_1 ... a_y | OBV >
        #      i.e. the elements of the lists act last-to-first, a then c, in
        #      each spin-subspace.

        if isinstance(init_obj, OBV):
            self.init_from_obvec(init_obj, **kwargs)
        else:
            self.init_from_rep(init_obj, **kwargs)

    def init_from_rep(self, r, **kwargs):

        rep = kwargs.get('rep', 'occ')

        c = kwargs.get('c', ((), ()))
        a = kwargs.get('a', ((), ()))

        if rep not in OBV.representations:
            OBV.OBV_C.error(f"Unknown occupancy basis vector representation: '{rep}'.")
        if not OBV.representations[rep]['typecheck'](r):
            OBV.OBV_C.error(f"Initialisation object {r} is of the wrong type.")

        if 'M' in kwargs:
            self.M = kwargs['M']
            self.S = kwargs['S']
        else:
            self.read_dim_from_r(r, rep)

        transformed_output = self.apply_operators_to_occ( self.rep_to_occ(r, rep), c, a)
        if transformed_output is not None:
            new_occ, trans_sig = transformed_output

            self.read_dim_from_r(new_occ, 'occlist')
            self.occ = self.rep_to_occ(new_occ, 'occlist')
            self.sig = trans_sig

    def read_dim_from_r(self, r, rep):
        if rep in ['occ', 'occlist']:
            self.M = len(r[0])
            self.S = (sum(r[0]), sum(r[1]))
        elif rep == 'flatocc':
            self.M = len(r) // 2
            self.S = (sum(r[:self.M]), sum(r[self.M:]))
        else:
            OBV.OBV_C.error(f"Invalid representation to infer dimension data from: '{rep}'.")

    def init_from_obvec(self, obvec, **kwargs):

        self.M = obvec.M

        c = kwargs.get('c', ((), ()))
        a = kwargs.get('a', ((), ()))

        transformed_output = self.apply_operators_to_occ(obvec.occ_to_rep('occ'), c, a)
        if transformed_output is not None:
            new_occ, trans_sig = transformed_output

            self.read_dim_from_r(new_occ, 'occlist')
            self.occ = self.rep_to_occ(new_occ, 'occlist')
            self.sig = trans_sig

    def apply_operators_to_occ(self, cur_occ, c, a):
        # we apply the fermionic operators
        # c_1 ... c_x a_1 ... a_y | OVB >

        occ_list = (list(cur_occ[0]), list(cur_occ[1]))

        total_jordan_wigner_string = 1

        for s in [0, 1]:
            for i in range(len(a[s]) - 1, -1, -1):
                # we find the jordan-wigner string of a[s][i]
                if sum(occ_list[s][:a[s][i]]) % 2 == 1:
                    total_jordan_wigner_string *= -1
                if occ_list[s][a[s][i]] == 0:
                    # destroys
                    return self.become_null()
                else:
                    occ_list[s][a[s][i]] = 0
            for i in range(len(c[s]) - 1, -1, -1):
                # we find the jordan-wigner string of c[s][i]
                if sum(occ_list[s][:c[s][i]]) % 2 == 1:
                    total_jordan_wigner_string *= -1
                if occ_list[s][c[s][i]] == 1:
                    # destroys
                    return self.become_null()
                else:
                    occ_list[s][c[s][i]] = 1

        return (occ_list, total_jordan_wigner_string)


    def become_null(self):
        self.S = None
        self.occ = None
        self.sig = 0
        return None

    def get_sig(self):
        # Returns self.sig and then forgets the sign.
        # Used when applying the sig info to an OBCV instance.
        # Erasing the sig value prevents overcounting.
        res = self.sig
        if self.sig not in [0, 1]:
            self.sig = 1
        return res

    # ---------------------- Representation conversions -----------------------

    def rep_to_occ(self, r, rep):
        # r is value of the vector in representation rep
        if rep == 'occ':
            return r
        elif rep == 'occlist':
            return (tuple(r[0]), tuple(r[1]))
        elif rep == 'flatocc':
            return (r[:self.M], r[self.M:])
        elif rep == 'exc':
            new_obj = OBV.get_HF_state(self.M, self.S[0], self.S[1], 'occlist')
            for s in [0, 1]:
                for i_s in range(len(r[s][0])):
                    new_obj[s][r[s][0][i_s]] = 0
                    new_obj[s][r[s][1][i_s] + self.S[s]] = 1
            return self.rep_to_occ(new_obj, 'occlist')

        OBV.OBV_C.error(f"Unknown representation '{rep}'.")

    def occ_to_rep(self, rep):
        # rep is the target representation
        if self.occ is None:
            return None

        if rep == 'occ':
            return self.occ
        elif rep == 'occlist':
            return (list(self.occ[0]), list(self.occ[1]))
        elif rep == 'flatocc':
            return self.occ[0] + self.occ[1]
        elif rep == 'exc':
            P = [[], []]
            Q = [[], []]
            for s in [0, 1]:
                for i_s in range(self.S[s]):
                    if self.occ[s][i_s] == 0:
                        P[s].append(i_s)
                for i_s in range(self.S[s], self.M):
                    if self.occ[s][i_s] == 1:
                        Q[s].append(i_s - self.S[s])
            return ((tuple(P[0]), tuple(Q[0])), (tuple(P[1]), tuple(Q[1])))

        OBV.OBV_C.error(f"Unknown representation '{rep}'.")

