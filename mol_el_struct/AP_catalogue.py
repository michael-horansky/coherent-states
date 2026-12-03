from project_management_utils.Access_Point import Access_Point

########################### ACCESS POINT CATALOGUE ############################

sep_coef_AP = Access_Point(
        "AP_separation_coefficient_variation.py",
        "For a given diatomic molecule, calculates its electronic ground state energy for different separation coefficients. The basis sample parameter tensor may be frozen to avoid re-sampling for each separation coefficient value.",
        [
            ["mol", str, None, "Molecule label. Must exist as a key in molecules_abstract.mol_catalogue"],
            ["N", int, None, "Size of basis sample (sans ref state) in the calculation. Time complexity is quadratic in N."],
            ["min_tries", int, None, "Minimal size of subsample for each basis state candidate. Time complexity is linear in min_tries."],
            ["method", str, "LEGS_RSOP", "Keyword specifying the parameter sampling method used (except for deformed c vals when freezing the basis)."],
            ["pr", str, "rp", "Phase randomisation for parameter tensor. \"ai\": as is. \"rs\": random sign. \"rp\" (default): random complex phase."],
            ["sym", str, "default", "Symmetrisation of parameter tensor across spin-subspaces. \"full\": tensors equal. \"phase\": elementwise magnitudes equal. \"none\": no symmetrisation. \"default\": phase for RHF, none for UHF."],
            ["heur", str, "struct", "Method for sampling candidate comparison. \"struct\": structured comparison based on feasibility. Default. \"score\": scoring function which estimates the error on energy eigenvalue calculation."],
            ["hybrid", int, 1, "Whether the sample is hybridized from the get-go. 1 (default): hybridized, | LE > considered when adding candidates. 0: not hybridized, basis consists purely of coherent states."],
            ["freeze_basis", int, 1, "Whether the parameter tensor is frozen based on the sampling for the default separation coefficient. 1: frozen. 0: not frozen (much higher time complexity)."],
            ["load_analysis", int, 0, "Whether the CI and CISD solution and derived properties are loaded from the disk for each molecule geometry. 0: no loading, the analysis is calculated from scratch. 1: loading."],
            ["load_base_dist", int, 0, "If 0, the calculation is performed for c=1.0 (default). If 1, it is assumed that the calculation was already performed and the sampled basis is loaded from disk."],
            ["c_restrict", int, 0, "Restricts the calculation to a single value of c. 0: no restriction, code runs for all values of c. n > 0: code is restricted to the value of c at index n-1, with n = 1 corresponding to c = 1.0."],
            ["ds_id", str, "RNCS", "Dataset identifier."],
            ["sys_id", str, "sto3g", "System identifier."],
            ["basis", str, "cc-pVDZ", "ABF specification."],
            ["N_MO", int, 0, "Number of spatial molecular orbitals per spin subspace. If zero (default), the full set (equal to number of AOs provided) is used."]
        ]
    )

N_MO_AP = Access_Point(
        "AP_N_MO_scaling.py",
        "For a given diatomic molecule, calculates its electronic ground state energy for different numbers of molecular orbitals. Either a target accuracy or a rule for choosing sample basis sizes must be provided.",
        [
            ["mol", str, None, "Molecule label. Must exist as a key in molecules_abstract.mol_catalogue"],
            ["N", int, None, "Enforced maximal size of basis sample in the calculation. Time complexity is quadratic in N. On early termination, a partial sample is saved, which can be later loaded and the calculation resumed."],
            ["min_tries", int, 0, "Minimal size of subsample for each basis state candidate. Time complexity is linear in min_tries. If zero (default), dataset is loaded from the disk together with its sampling strategy."],
            ["max_tries", int, 0, "Maximal size of subsample for each basis state candidate. If zero (default), this value is set to min_tries * 10."],
            ["method", str, "LEGS_RSOP", "Keyword specifying the parameter sampling method used."],
            ["pr", str, "rp", "Phase randomisation for parameter tensor. \"ai\": as is. \"rs\": random sign. \"rp\": random complex phase."],
            ["sym", str, "default", "Symmetrisation of parameter tensor across spin-subspaces. \"full\": tensors equal. \"phase\": elementwise magnitudes equal. \"none\": no symmetrisation. \"default\": phase for RHF, none for UHF."],
            ["heur", str, "struct", "Method for sampling candidate comparison. \"struct\": structured comparison based on feasibility. Default. \"score\": scoring function which estimates the error on energy eigenvalue calculation."],
            ["hybrid", int, 1, "Whether the sample is hybridized from the get-go. 1 (default): hybridized, | LE > considered when adding candidates. 0: not hybridized, basis consists purely of coherent states."],
            ["idx", int, 0, "Dataset index."],
            ["basis", str, "cc-pVDZ", "ABF specification."],
            ["N_MO", int, 0, "Number of spatial molecular orbitals per spin subspace. If zero (default), the full set (equal to number of AOs provided) is used."]
        ]
    )

prepare_N_MO_AP = Access_Point(
        "AP_prepare_N_MO_scaling.py",
        "Creates a molecule from given specifications, calculates the FCI and LE states, and saves the results to disk.",
        [
            ["mol", str, None, "Molecule label. Must exist as a key in molecules_abstract.mol_catalogue"],
            ["basis", str, "cc-pVDZ", "ABF specification."],
            ["N_MO", int, 0, "Number of spatial molecular orbitals per spin subspace. If zero (default), the full set (equal to number of AOs provided) is used."],
            ["HF", str, "default", "Hartree-Fock method used to create the molecular orbital basis. Options: \"RHF\": restricted Hartree-Fock, suitable for singletons. \"UHF\": unrestricted Hartree-Fock, allows for spin-subspace asymmetry. \"default\": HF method is automatically selected based on the molecule's spin."],
            ["scale", float, 1.0, "Relevant atomic bond length coefficient. At 1.0 (default), the molecule is approximately relaxed."]
        ]
    )
