# -----------------------------------------------------------------------------
# -------------------------- class Parameter_Sampler --------------------------
# -----------------------------------------------------------------------------
# This class creates an object which can sample random numbers from certain PD
# distributions using named algorithms.
# It can be passed to iterative methods which create samples of physical
# objects, such as CS samples.
# ---------- Storage
# Each instance possesses the method 'dump', which returns a representative
# object.
# The class possesses the method 'load', which returns an instance of the class
# initialised from the same representative object.

import numpy as np

import functions

from project_management_utils.color import color
from project_management_utils import journal
from project_management_utils.Correspondent import Correspondent

class Parameter_Sampler:

    methods = {
            "MNDp" : {
                    "title" : "Multivariate normal distribution (phase randomisation)",
                    "desc" : "A multi-dimensional Gaussian distribution constructed from given means, variances, and covariances. Diagonalises the covariance matrix to generate independent variables and then reconstructs the original variables. Clips non-positive eigenvalues to ensure safe sampling.",
                    "properties" : {
                            "m" : "List of means of the N random variables. N is inferred from len(m).",
                            "S" : "Covariance matrix of the N random variables. Shape must be (len(m), len(m)).",
                            "pr" : "Phase randomisation for parameter tensor. \"ai\": as is. \"rs\": random sign. \"rp\": random complex phase."
                        },
                    "correspondent" : Correspondent({"ID" : f"S_MNDp", "label" : f"Sampler (MNDp)", "color" : ("magenta", True)})
                },
            "MNDps" : {
                    "title" : "Multivariate normal distribution with spin-subspace symmetrisation",
                    "desc" : "A multi-dimensional Gaussian distribution constructed from given means, variances, and covariances. Diagonalises the covariance matrix to generate independent variables and then reconstructs the original variables. Clips non-positive eigenvalues to ensure safe sampling. Enforces a certain amount of symmetry between the two spin-subspaces.",
                    "properties" : {
                            "m" : "List of means of the N random variables. N is inferred from len(m). Unless sym is 'none', N only covers one spin-subspace, and thus the output is doubled in dimension.",
                            "S" : "Covariance matrix of the N random variables. Shape must be (len(m), len(m)).",
                            "pr" : "Phase randomisation for parameter tensor. \"ai\": as is. \"rs\": random sign. \"rp\": random complex phase.",
                            "sym" : "Symmetrisation of parameter tensor across spin-subspaces. \"full\": tensors equal. \"phase\": elementwise magnitudes equal. \"none\": no symmetrisation."
                        },
                    "correspondent" : Correspondent({"ID" : f"S_MNDps", "label" : f"Sampler (MNDps)", "color" : ("magenta", True)})
                }
        }

    @classmethod
    def load(cls, obj):
        # obj is the output of the save method
        if not isinstance(obj, dict):
            journal.error(f"Loading object for Parameter_Sampler must be of type 'dict'. Provided type: '{type(obj)}'.", err = TypeError)
        if 'method' not in obj:
            journal.error(f"Loading object missing required key 'method'.", err = ValueError)
        if obj['method'] not in Parameter_Sampler.methods:
            journal.error(f"Unknown method '{obj['method']}' encountered when loading Parameter_Sampler.", err = ValueError)
        if 'properties' not in obj:
            journal.error(f"Loading object missing required key 'properties'.", err = ValueError)
        for prop in Parameter_Sampler.methods[obj['method']]['properties']:
            if prop not in obj['properties']:
                journal.error(f"Missing required property '{prop}' in loading object.", err = ValueError)

        return cls(obj['method'], **obj['properties'])

    def __init__(self, method, **kwargs):
        # method [string] is a keyword which specifies what sampling method (family of PDFs) is used.
        # It must be found in Parameter_Sampler.methods.keys().
        # kwargs are properties of the PDF, stored in a dictionary self.properties. All keywords listed in the documentation of the method must be present.


        if method not in Parameter_Sampler.methods.keys():
            journal.error(f"Method {method} not a valid method. Parameter Sampler cannot be initialised.")
            self.print_methods()
            quit()

        self.method = method
        self.properties = kwargs

        self.log = Parameter_Sampler.methods[self.method]["correspondent"]

        for req_prop in Parameter_Sampler.methods[self.method]["properties"].keys():
            if req_prop not in self.properties.keys():
                self.log.error(f"Missing property: '{req_prop}' ({Parameter_Sampler.methods[self.method]['properties'][req_prop]}).")
                quit()

        self.log.write(f"Parameter Sampler successfully initialised. Chosen method: {Parameter_Sampler.methods[self.method]['title']}.")

        self.sampling_methods = {
            "MNDp" : self.get_sample_MNDp,
            "MNDps" : self.get_sample_MNDps
        }

    def print_methods(self):
        # Needs to be an instance method since it uses the provided journal
        self.log.write("Available sampling methods:")
        self.log.print_itemize(Parameter_Sampler.methods)


    def get_sample(self, N = 1):
        # N is the size of the sample.
        # The output is an (N, ...) array, where the remaining elements of the shape are determined by the sampling method

        if N > 1:
            res = []
            for n in range(N):
                res.append(self.get_sample())
            return(res)

        return(self.sampling_methods[self.method]())

    def dump(self):
        return {
                'method' : self.method,
                'properties' : self.properties
            }

    # --------------------------- Sampling methods ----------------------------

    def get_sample_MNDp(self):

        # We obtain the random, normally-distributed Z
        eigvals, eigvecs = np.linalg.eigh(self.properties["S"])
        eigvals = np.clip(eigvals, 0, None)
        L = eigvecs * np.sqrt(eigvals)[None, :]
        randvar = np.random.randn(self.properties["S"].shape[0])
        Z_real = randvar @ L.T + self.properties["m"]

        # We then apply phase randomisation
        Z = Z_real * functions.randsign_mask((self.properties["S"].shape[0],), self.properties["pr"])


    def get_sample_MNDps(self):


        # We obtain the random, normally-distributed Z
        eigvals, eigvecs = np.linalg.eigh(self.properties["S"])
        eigvals = np.clip(eigvals, 0, None)
        L = eigvecs * np.sqrt(eigvals)[None, :]
        randvar = np.random.randn(self.properties["S"].shape[0])
        Z_real = randvar @ L.T + self.properties["m"]

        # We then apply phase randomisation
        Z = Z_real * functions.randsign_mask((self.properties["S"].shape[0],), self.properties["pr"])

        if self.properties["sym"] == "full":
            # We simply copy the sample into the other spin-subspace

            return(np.array([Z, Z.copy()]))

        elif self.properties["sym"] == "phase":
            # We copy the magnitudes of Z into the other spin-subspace and then randomise their phases

            return(np.array([Z, Z.copy() * functions.randsign_mask((self.properties["S"].shape[0],), "rp")]))


        elif self.properties["sym"] == "none":
            # No symmetrisation. Z is the output we wanted.
            return(Z)

            #return(np.array([Z[:int(len(Z) / 2)], Z[int(len(Z) / 2):]]))


