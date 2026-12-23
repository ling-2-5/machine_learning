"""Problem 3: complete these two functions; coding-agent use is optional.

Use your derivations in 3(a) and 3(b), and verify your implementation.
No agent interaction record is required for this part.
Do not change the experiment framework, random seed, or public tests.
"""

import numpy as np


def fit_polynomial(design_matrix, labels):
    """Return least-squares coefficients in the RAW Legendre basis.

    design_matrix: (n, K+1), column k is L_k(x_i), including L_0 = 1.
    labels: (n,) for one dataset, or (n, m) for m separate label vectors.
    Return shape (K+1,) or (K+1, m), respectively.

    Each labels column is an independent fit on the same input points.
    Use a stable least-squares solver (e.g. QR/SVD), not an explicit inverse.
    Do not add regularization, convert to powers of x, or modify inputs.
    Only the training design and labels are available to this function.
    """
    # The least-squares problem is
    #
    #     min_w || design_matrix @ w - labels ||_2^2.
    #
    # np.linalg.lstsq solves this without explicitly forming or inverting
    # (X^T X). That is important here because Legendre design matrices can be
    # ill-conditioned; an explicit inverse or normal-equation solve could lose
    # substantial numerical accuracy. NumPy uses an SVD/QR-based least-squares
    # routine instead.
    #
    # For a 1-D labels vector of shape (n,), the result has shape (K+1,).
    # For a 2-D labels array of shape (n, m), lstsq solves all m columns
    # independently and returns shape (K+1, m). In both cases the first index
    # is the RAW Legendre coefficient: index k multiplies L_k(x).
    #
    # rcond=None lets NumPy use its machine-precision-based cutoff for small
    # singular values. No regularization is applied, as required.
    #
    # lstsq returns several outputs; the first one, [0], is the coefficient
    # array we need. Neither input array is modified.
    coefficients = np.linalg.lstsq(design_matrix, labels, rcond=None)[0]
    return coefficients


def population_error(coefficients, target_coefficients):
    """Return the analytic E_out with respect to Uniform[-1, 1].

    coefficients: (K+1,) or (K+1, m), from fit_polynomial.
    target_coefficients: (Q_g+1,) or (Q_max+1, m) in the RAW
        Legendre basis. The framework has ALREADY divided a_q by C_Q.
        A target of lower degree has zero coefficients above its degree.
    Return a scalar for 1-D inputs, or shape (m,) for 2-D inputs.

    The two arrays may have different numbers of rows. Include all terms
    in the target, including those above the fitted model's degree.
    Apply your orthogonality formula from 3(b); no sampled test set,
    numerical integration, or observation-noise term is needed here.
    Do not modify the inputs or renormalize the target coefficients.
    """
    # For the uniform input distribution on [-1, 1], the Legendre
    # orthogonality relation is
    #
    #     E_x[L_i(x) L_j(x)] = delta_ij / (2j + 1).
    #
    # The factor 1/(2j+1) already includes the uniform density 1/2: the raw
    # integral of L_j(x)^2 is 2/(2j+1), and multiplying by 1/2 gives 1/(2j+1).
    #
    # If w_j are the fitted coefficients and t_j are the target coefficients,
    # then f_K(x) - g(x) = sum_j (w_j - t_j) L_j(x), where a coefficient is
    # zero when that basis function is absent from either representation:
    # w_j = 0 for j > K and t_j = 0 above the target degree. Orthogonality
    # removes every cross term, so
    #
    #     E_out(f_K) = sum_j (w_j - t_j)^2 / (2j + 1).
    #
    # This is exactly the coefficient-residual formula from Problem 3(b).
    # No test sample, numerical integration, or observation-noise term is used.
    fitted = np.asarray(coefficients, dtype=float) # wj, input
    target = np.asarray(target_coefficients, dtype=float) # tj,

    # The fitted and target representations can have different numbers of
    # raw Legendre coefficients. Use the longer length and treat missing
    # coefficients as zero. np.pad creates new arrays, so the caller's inputs
    # are never modified.
    coefficient_count = max(fitted.shape[0], target.shape[0]) # max(D,K)

    def pad_coefficients(array): # add 0 after short arrays
        rows_to_add = coefficient_count - array.shape[0]
        if rows_to_add == 0:
            return array
        pad_width = [(0, rows_to_add)] + [(0, 0)] * (array.ndim - 1)
        return np.pad(array, pad_width, mode="constant", constant_values=0.0)

    fitted_padded = pad_coefficients(fitted)
    target_padded = pad_coefficients(target)

    # Coefficient residual d_j = w_j - t_j for each Legendre basis function.
    residual = fitted_padded - target_padded

    # Weights 1/(2j+1), j = 0, ..., coefficient_count-1.
    weights = 1.0 / (2.0 * np.arange(coefficient_count) + 1.0)

    # Both 1-D: one scalar population error for one target/model pair.
    if fitted.ndim == 1 and target.ndim == 1: # ndim=1, array, ndim=2, matrix(sum by axis)
        return float(np.sum(weights * residual**2)) # sum (wj-tj)^2/(2j+1)

    # Batched case: each column is an independent model/target pair. The
    # weights broadcast down the coefficient axis, and summing over axis 0
    # returns one analytic error per column, shape (m,).
    if residual.ndim == 1:
        residual = residual[:, None]
    weights = weights[:, None]
    errors = np.sum(weights * residual**2, axis=0)
    return errors
