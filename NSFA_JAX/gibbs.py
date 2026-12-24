"""Lightweight estimator wrapper for the functional NSFA sampler."""

import numpy as np

from ._factor_scores import sample_factor_scores
from ._posterior import montecarlo_sigma_mean
from .GS_NSFA import (
    GS_NSFA,
    _DEFAULT_GAUSSIAN_K,
    _DEFAULT_INIT_SEED,
    _require_complete_data,
    _validate_init,
)

__all__ = ["GibbsNSFA"]


class GibbsNSFA:
    """Fit NSFA with a sklearn-style interface and no factor alignment.

    Additional sampler hyperparameters can be supplied as keyword arguments;
    they are forwarded unchanged to :func:`GS_NSFA`. ``G_hat_`` and
    ``posterior_inclusion_probabilities_`` summarize arbitrary storage slots,
    whose factor identities can change between draws. They are not aligned
    factor estimates or inclusion probabilities for named biological factors.
    ``Sigma_mean_`` is invariant to factor signs and permutations.
    """

    def __init__(
        self,
        max_factors,
        *,
        alpha=1.0,
        n_iter=2000,
        burn_in=1000,
        thin=1,
        center=True,
        init="ibp",
        gaussian_k=_DEFAULT_GAUSSIAN_K,
        init_seed=_DEFAULT_INIT_SEED,
        seed=None,
        verbose=True,
        **sampler_kwargs,
    ):
        _validate_init(init)
        self.max_factors = max_factors
        self.alpha = alpha
        self.n_iter = n_iter
        self.burn_in = burn_in
        self.thin = thin
        self.center = center
        self.init = init
        self.gaussian_k = gaussian_k
        self.init_seed = init_seed
        self.seed = seed
        self.verbose = verbose
        self.sampler_kwargs = dict(sampler_kwargs)

    def _check_fitted(self):
        if not hasattr(self, "G_samples_"):
            raise RuntimeError("GibbsNSFA is not fitted; call fit(Y) first")

    def fit(self, Y, observed_mask=None):
        """Fit using observed entries to estimate each feature's mean.

        Numerical values under a False mask are held-out truth for scoring;
        they do not contribute to centering or parameter inference. When
        ``center=True``, every feature must have at least one observed entry.
        Use ``center=False`` with an externally specified zero-mean model to
        fit a feature with no observations. Both ``init="ppca"`` and
        ``init="gaussian"`` require complete data, with or without centering.
        """
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim != 2 or min(Y.shape) < 1 or not np.isfinite(Y).all():
            raise ValueError("Y must be a nonempty finite (N, D) matrix")
        if observed_mask is not None:
            observed_mask = np.asarray(observed_mask, dtype=bool)
            if observed_mask.shape != Y.shape:
                raise ValueError("observed_mask must have the same shape as Y")
            if self.init != "ibp":
                _require_complete_data(self.init, Y, observed_mask)
        self.n_samples_, self.n_features_in_ = Y.shape
        if self.center:
            if observed_mask is None:
                self.y_offset_ = Y.mean(axis=0)
            else:
                counts = observed_mask.sum(axis=0)
                if np.any(counts == 0):
                    columns = np.flatnonzero(counts == 0).tolist()
                    raise ValueError(
                        "center=True requires observed entries in every feature; "
                        f"features {columns} have none. Use center=False for an "
                        "externally specified zero-mean model."
                    )
                self.y_offset_ = np.where(observed_mask, Y, 0.0).sum(axis=0) / counts
            Y = Y - self.y_offset_
        else:
            self.y_offset_ = np.zeros(Y.shape[1], dtype=np.float64)
        Y = Y.astype(np.float32)
        if not np.isfinite(Y).all():
            raise ValueError("centered Y is not representable in float32")

        out = GS_NSFA(
            Y,
            self.max_factors,
            observed_mask=observed_mask,
            n_iter=self.n_iter,
            burn_in=self.burn_in,
            thin=self.thin,
            alpha=self.alpha,
            init=self.init,
            gaussian_k=self.gaussian_k,
            init_seed=self.init_seed,
            seed=self.seed,
            verbose=self.verbose,
            **self.sampler_kwargs,
        )
        self.raw_output_ = out
        self.G_samples_ = out["G"]
        self.Z_samples_ = out["Z"]
        self.sigma2_samples_ = out["sigma2"]
        self.K_samples_ = out["K"]
        self.alpha_samples_ = out["alpha"]
        self.seed_ = out["seed"]
        self.runtime_sec_ = out["runtime_sec"]
        self.timings_ = out["timings"]
        self.chain_diagnostics_ = out["chain_diagnostics"]
        self.move_counts_ = out["move_counts"]
        self.G_hat_ = self.G_samples_.mean(axis=0)
        self.sigma2_hat_ = self.sigma2_samples_.mean(axis=0)
        self.posterior_inclusion_probabilities_ = self.Z_samples_.mean(axis=0)
        proposals = self.move_counts_["proposals"]
        acceptances = self.move_counts_["acceptances"]
        self.birth_acceptance_rate_ = acceptances / proposals if proposals else np.nan
        effective = sum(
            self.move_counts_[name]
            for name in ("accepted_births", "accepted_deaths", "accepted_replacements")
        )
        nonempty = self.move_counts_["nonempty_proposals"]
        self.effective_move_acceptance_rate_ = effective / nonempty if nonempty else np.nan
        self.k_change_rate_ = (
            self.move_counts_["k_changed_sweeps"] / self.move_counts_["sweeps"]
        )
        self._sigma_cache = {}
        return self

    def n_factors(self):
        self._check_fitted()
        return int(np.median(self.K_samples_))

    def k_summary(self, level=0.95):
        self._check_fitted()
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        tail = (1.0 - level) / 2.0
        return {
            "mean": float(self.K_samples_.mean()),
            "median": float(np.median(self.K_samples_)),
            "ci": tuple(
                float(v)
                for v in np.quantile(self.K_samples_, [tail, 1.0 - tail])
            ),
            "n_draws": int(self.K_samples_.size),
        }

    @property
    def Sigma_mean_(self):
        self._check_fitted()
        if "mean" not in self._sigma_cache:
            self._sigma_cache["mean"] = montecarlo_sigma_mean(
                self.G_samples_, self.sigma2_samples_
            )
        return self._sigma_cache["mean"]

    def sample_factors(self, Y, *, seed=None, batch_size=32):
        self._check_fitted()
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim != 2 or Y.shape[1] != self.n_features_in_:
            raise ValueError("Y has an incompatible feature dimension")
        Y = (Y - self.y_offset_).astype(np.float32)
        return sample_factor_scores(
            Y,
            self.G_samples_,
            self.sigma2_samples_,
            seed=seed,
            batch_size=batch_size,
        )
