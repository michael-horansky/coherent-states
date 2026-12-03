from project_management_utils import Aggregator

mol_solver_degenerate_aggregator = Aggregator()

# Molecule structure parameters

mol_solver_degenerate_aggregator.register_parameters({
        'mol' : {'label' : 'molecule'},
        'scale' : {'label' : 'mol scale'},
        'HF_method' : {'label': 'HF method'},
        'basis' : {'label': 'basis'},
        # NOTE add spin here?
        'N_MO' : {'label' : 'No. of MOs'}
    })

# Derived molecule properties

mol_solver_degenerate_aggregator.register_parameters({
        'E_ref' : {'label' : 'reference state energy'},
        'E_FCI' : {'label' : 'FCI energy'},
        'E_CISD' : {'label' : 'CISD energy'}
    })

# Parameter sampling strategy parameters

mol_solver_degenerate_aggregator.register_parameters({
        'p_method' : {'label' : 'param. sampling method'},
        'pr' : {'label' : 'phase rand.'},
        'sym' : {'label' : 'spin-symmetrisation'}
    })


# Sample basis parameters

mol_solver_degenerate_aggregator.register_parameters({
        'min_tries' : {'label' : 'min. candidates per vector'},
        'max_tries' : {'label' : 'max. candidates per vector'},
        'heur' : {'label' : 'candidate selection heuristic'}
    })

# Datapoint identification

mol_solver_degenerate_aggregator.register_parameters({
        'ds' : {'label' : 'dataset label'},
        'N' : {'label' : 'total basis size'},
        'E [H]' : {'label' : 'G.s. energy [Hartree]', 'identifying' : False}
    })



# Derived properties

def score_func(E, E_ref, E_FCI):
    # All are tuples (value, error)
    res = (E_ref[0] - E[0]) / (E_ref[0] - E_FCI[0])
    err = E[1] / (E_ref[0] - E_FCI[0])
    return (res, err)

mol_solver_degenerate_aggregator.register_transformations({
        'score' : {
                'label' : '(E_ref - E) / (E_ref - E_FCI)',
                'p' : ['E [H]', 'E_ref', 'E_FCI'],
                'f' : score_func,
                'error_sensitive' : True,
                'identifying' : False
            },
        'score_CISD' : {
                'label' : '(E_CISD - E) / (E_CISD - E_FCI)',
                'p' : ['E [H]', 'E_CISD', 'E_FCI'],
                'f' : score_func,
                'error_sensitive' : True,
                'identifying' : False
            }
    })
