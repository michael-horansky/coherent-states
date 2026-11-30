# -----------------------------------------------------------------------------
# -------------------------------- class OBCV ---------------------------------
# -----------------------------------------------------------------------------
# Occupancy Basis Composite Vector.
#
# Represents a linear superposition of occupancy basis vectors.

import numpy as np

from project_management_utils.Correspondent import Correspondent

from coherent_states.OBV import OBV

class OBCV():

    # -------------------------------------------------------------------------
    # --------------------------- class properties ----------------------------
    # -------------------------------------------------------------------------

    # ------------------------------ properties -------------------------------

    OBCV_C = Correspondent({"ID" : f"OBCV", "label" : f"OBCV", "color" : ("green", False)})

    # -------------------------------- methods --------------------------------

    # CISD methods

    @classmethod
    def get_CISD(M, S_a, S_b = None):
        if S_b is None:
            S_b = S_a

    @staticmethod
    def str_to_prom_tuple(prom_str):
        # Restoring on data load

        proms_by_spin = prom_str.lstrip("(").rstrip(")").split(")), ((")
        index_lists_alpha = proms_by_spin[0].lstrip("(").rstrip(")").split("), (")
        index_lists_beta = proms_by_spin[1].lstrip("(").rstrip(")").split("), (")

        if index_lists_alpha[0] == '':
            index_lists_alpha_tuple = ((), ())
        else:
            index_lists_alpha_tuple = tuple([tuple([int(x) for x in occ.rstrip(",").split(", ")]) for occ in index_lists_alpha])
        if index_lists_beta[0] == '':
            index_lists_beta_tuple = ((), ())
        else:
            index_lists_beta_tuple = tuple([tuple([int(x) for x in occ.rstrip(",").split(", ")]) for occ in index_lists_beta])

        return( (
            index_lists_alpha_tuple,
            index_lists_beta_tuple
            ) )

    @classmethod
    def json_load(cls, obj, **kwargs):
        res = cls()
        res.v = {OBV(OBCV.str_to_prom_tuple(strvec), rep = 'exc', **kwargs).occ : coef for strvec, coef in obj.items()}
        return res

    # -------------------------------------------------------------------------
    # -------------------------- instance properties --------------------------
    # -------------------------------------------------------------------------

    def __init__(self, init_obj = None, **kwargs):

        # init_obj can be one of the following:
        #   -None: an empty composite vector is created
        #   -OBV instance: the created vector equals that OBV
        #   -a dict {OBV : coef} or OBCV instance: these kwargs are accepted:
        #      -'c' / 'a' : tuples of lists of creation/annihilation operators
        #      acting on this composite vector. By convention, the resulting
        #      vector is equal to
        #        c_1 ... c_x a_1 ... a_y | OBCV >
        #      i.e. the elements of the lists act last-to-first, a then c, in
        #      each spin-subspace.

        if init_obj is None:
            self.v = {}
        elif isinstance(init_obj, OBV):
            self.v = {}
            self.add(OBV(init_obj, **kwargs), 1.0)
        elif isinstance(init_obj, dict):
            self.v = {}
            for vec, coef in init_obj.items():
                if isinstance(vec, OBV):
                    self.add(OBV(vec, **kwargs), coef)
                elif isinstance(vec, tuple):
                    self.add(OBV(vec, rep = 'occ', **kwargs), coef)
        elif isinstance(init_obj, OBCV):
            self.v = {}
            for vec, coef in init_obj.v.items():
                self.add(OBV(vec, rep = 'occ', **kwargs), coef)
        else:
            OBCV.OBCV_C.error(f"Unknown OBCV initialisation object type: '{type(init_obj)}'.", err = TypeError)

    def add(self, vec, coef):
        # vec is an OBV instance
        if vec.occ is None:
            return
        elif vec.occ in self.v:
            self.v[vec.occ] += coef * vec.get_sig()
        else:
            self.v[vec.occ] = coef * vec.get_sig()

    def add_OBCV(self, compvec, coef):
        for occ, c in compvec.v.items():
            if occ in self.v:
                self.v[occ] += c * coef
            else:
                self.v[occ] = c * coef

    def c(self, vec, rep = None, **kwargs):
        # gets the coef of c
        if isinstance(vec, OBV):
            return self.v.get(vec.occ, 0.0)
        aux_obv = OBV(vec, rep = rep, **kwargs)
        return self.v.get(aux_obv.occ, 0.0)



    def __add__(self, other):
        # Summing two composite vectors
        res = OBCV(self)
        for vec, coef in other.v.items():
            res.add(OBV(vec, rep = 'occ'), coef)
        return res

    def __mul__(self, c):
        if isinstance(c, OBCV):
            # inner product
            res = 0.0
            for vec, coef in self.v.items():
                if vec in c.v:
                    res += np.conjugate(coef) * c.v[vec]
            return res

        # scalar mult
        res = OBCV(self)
        for vec in res.v:
            res.v[vec] *= c
        return res

    # -------------------------- json serialisation ---------------------------

    def json_dump(self):
        return {str(OBV(vec, rep = 'occ').occ_to_rep('exc')) : coef for vec, coef in self.v.items()}


