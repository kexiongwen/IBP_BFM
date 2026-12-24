"""Unrotated PPCA on the prepared observations-by-features matrix.

Adapted from SRSR_GS (srsr_gs/_ppca.py) and CSP_BFM (CSP_JAX/_ppca.py).
https://github.com/kexiongwen/SRSR_GS/blob/e74aa298af44a6348f3f53f5d10ae8932776cb19/srsr_gs/_ppca.py
"""
# MIT License
#
# Copyright (c) 2026
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np


def ppca_seeds(Y, max_factors):
    """Return padded PPCA loadings and the estimated noise variances."""
    Y = np.asarray(Y)
    if Y.ndim != 2 or min(Y.shape) == 0 or not np.isfinite(Y).all():
        raise ValueError("PPCA requires a nonempty finite matrix")
    n, p = Y.shape
    limits = np.finfo(Y.dtype)
    # Work in float64 on the host, but measure rank at the input precision.
    _, d, vt = np.linalg.svd(Y.astype(np.float64, copy=False), full_matrices=False)
    rank = int(np.count_nonzero(d > max(n, p) * limits.eps * d[0]))
    if rank < 2:
        raise ValueError(f"PPCA requires numerical rank >= 2, got {rank}")
    q = min(50, rank - 1)
    if q > max_factors:
        raise ValueError(
            f"PPCA needs q={q} axes but max_factors={max_factors}. "
            "Increase max_factors and allow room for new factors."
        )

    # Include the whole tail, even below the rank cutoff. For p > n the
    # denominator also counts the zero eigenvalues absent from the thin SVD.
    with np.errstate(over="ignore", invalid="ignore"):
        spectrum = d**2 / n
        v = spectrum[q:].sum() / (p - q)
    if not np.sqrt(limits.tiny) <= v <= limits.max:
        raise ValueError("PPCA noise variance is outside the solver range. Rescale Y.")

    G = np.zeros((p, max_factors), dtype=Y.dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        G[:, :q] = vt[:q].T * np.sqrt(np.maximum(spectrum[:q] - v, 0.0))
    if not np.isfinite(G).all():
        raise ValueError("PPCA loadings overflow. Rescale Y.")

    return G, np.full(p, v, dtype=Y.dtype)
