"""Native IBP sampler with the Section 6.1 settings and storage limit."""

NAME = "ibp"
PACKAGE = "NSFA_JAX"
STARTS = {"ppca": "ppca", "standard_normal": "gaussian"}
PPCA_RULE = "min(50, rank - 1)"
PPCA_INIT_SEED = None
MODEL = dict(max_factors=128, gaussian_k=50, center=False, alpha=1., sample_alpha=True,
             e_alpha=1., f_alpha=1., sample_noise=True, a_noise=1., b_noise=.3,
             isotropic=False, share_noise=False, sample_loading=True, per_factor=True,
             c_loading=1., d_loading=1., learn_loading_scale=False, proposal_pi=.1,
             proposal_scale=1.)
WIDTH = MODEL["max_factors"]
CPU_DEFAULT = True


def sample(X, start, seeds, model):
    """Retain all slots. The number of active factors may change at each sweep."""
    import jax
    from NSFA_JAX import GibbsNSFA

    options = dict(model)
    if start == "ppca":
        options.pop("gaussian_k")
    else:
        options["init_seed"] = seeds["init_seed"]
    with jax.enable_x64(False):
        fit = GibbsNSFA(**options, init=STARTS[start], seed=seeds[start], verbose=False).fit(X)
    return fit.G_samples_, fit.sigma2_samples_, fit.timings_["pure_sampling_sec"]
