"""Student release: implement the core of HW2 Problem 2(b) with a coding agent.

X: (n, d), one_hot: (n, K), theta: (d, K).
The last column of X is a constant feature. There is no separate bias b.
Use the analytic gradient from Problem 2(a) and implement updates yourself.
Do not use a ready-made classifier or optimizer for the required experiment.
You may use autodiff only as an independent check, not for training.

Preserve these function signatures. Do not mutate input arrays in place.
Edit this file, not framework.py, run.py, or the fixed experiment settings.
"""

import numpy as np


def softmax(logits):
    """Return stable row-wise probabilities for an (n, K) score matrix.

    Each row of ``logits`` contains the K class scores (also called logits)
    for one sample. Softmax converts those scores into probabilities:

        softmax(z)_j = exp(z_j) / sum_k exp(z_k),    j = 1, ..., K.

    The probabilities in each row are nonnegative and sum to one. Because the
    same constant can be subtracted from every score in a row without changing
    the ratio of exponentials, we subtract that row's maximum before calling
    ``exp``. This "max-shift" trick prevents overflow when scores are large
    (for example, exp(1000) would overflow) while leaving the exact
    probabilities unchanged.

    Parameters
    ----------
    logits : ndarray of shape (n, K)
        Raw class scores, one row per sample. The input is not modified.

    Returns
    -------
    ndarray of shape (n, K)
        Row-wise class probabilities. Every row is nonnegative and sums to 1.
    """
    # Row maxima with keepdims=True have shape (n, 1), so NumPy broadcasts them
    # across all K columns. Subtracting them shifts every row by its own constant.
    row_max = np.max(logits, axis=1, keepdims=True)

    # The shift makes the largest entry in each row exactly zero, so every
    # exponent is at most exp(0) = 1 and overflow is avoided.
    shifted = logits - row_max
    exponentials = np.exp(shifted)

    # Normalizing each row turns the exponentials into probabilities.
    # keepdims=True again gives shape (n, 1) for correct broadcasting.
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def cross_entropy(logits, one_hot):
    """Return scalar mean cross-entropy for one-hot labels, without L2 penalty.

    For sample i, cross-entropy is

        H(l_i, q_i) = -sum_k l_ik * log(q_ik),

    where q_i = softmax(z_i). The reported value is the average over all n
    samples, matching the objective in Problem 2(a):

        L = (1/n) sum_i H(l_i, q_i).

    Computing log(softmax(z)) directly can produce log(0) when a class
    probability underflows to zero. Instead, we use the numerically stable
    log-sum-exp identity

        log(q_ik) = z_ik - logsumexp(z_i),

    where logsumexp(z_i) = max_j z_ij + log(sum_j exp(z_ij - max_j z_ij)).
    The loss is therefore computed directly from the logits, never from
    underflowed probabilities, and probabilities are not clipped.

    Parameters
    ----------
    logits : ndarray of shape (n, K)
        Raw class scores, one row per sample.
    one_hot : ndarray of shape (n, K)
        One-hot label matrix. Each row has exactly one 1 at the true class.

    Returns
    -------
    float
        Mean cross-entropy over the n samples.
    """
    # Number of samples; the loss is a mean, not a sum.
    n_samples = logits.shape[0]

    # Stable log-sum-exp per row. row_max has shape (n, 1).
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    log_sum_exp = row_max + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True)) # stable log-sum-exp trick

    # log_probs has shape (n, K) and equals log softmax(logits) row by row.
    # Since one_hot selects only the true class, the sum below is exactly
    # -log(q_i,true_class) for each sample.
    log_probs = logits - log_sum_exp
    per_sample_loss = -np.sum(one_hot * log_probs, axis=1)

    # Average the per-sample losses to obtain the scalar objective L.
    return float(np.mean(per_sample_loss))


def gradient(theta, X, one_hot):
    """Return the analytic mean-loss gradient derived in 2(a), shape (d, K).

    Preserve the lecture convention: class parameters are COLUMNS of theta.
    The derivation gives, for the mean cross-entropy objective,

        grad_Theta L = (1/n) sum_i x_i (q_i - l_i)^T
                     = (1/n) X^T (Q - L),

    where:
      * X input is (n, d) with one sample per row and the constant feature included;
      * Q predictions Q = softmax(theta^T X), is (n, K) with row i equal to q_i = softmax(theta^T x_i);
      * L one-hot labels L = (n, K) with row i equal to the one-hot label l_i;
      * theta is (d, K)parameter, so each column holds the parameters of one class.

    The key sign is (q_i - l_i), not (l_i - q_i). The outer-product form
    x_i (q_i - l_i)^T is a (d, 1) times (1, K) product, producing a (d, K)
    matrix; stacking and averaging those outer products is exactly the matrix
    product X^T (Q - L) / n.

    Parameters
    ----------
    theta : ndarray of shape (d, K)
        Current parameter matrix. Not modified.
    X : ndarray of shape (n, d)
        Training features, including the appended constant feature.
    one_hot : ndarray of shape (n, K)
        One-hot labels.

    Returns
    -------
    ndarray of shape (d, K)
        Analytic gradient of the mean cross-entropy loss.
    """
    # Logits: row i is theta^T x_i, shape (n, K).
    logits = X @ theta

    # Predicted class probabilities Q, shape (n, K).
    probabilities = softmax(logits) # =q

    # X.T has shape (d, n), and (probabilities - one_hot) has shape (n, K).
    # Their product is (d, K): feature-by-class, matching theta.
    # Dividing by n applies the 1/n averaging from the objective.
    return X.T @ (probabilities - one_hot) / X.shape[0]


def gd_step(theta, learning_rate, grad_fn):
    """Return one full-batch GD update; grad_fn(parameter) returns its gradient.

    Gradient descent moves the parameters opposite to the gradient:

        Theta_{k+1} = Theta_k - mu * grad L(Theta_k),

    where mu is the learning rate. The gradient is evaluated at the CURRENT
    parameter theta, which is the only evaluation point used by plain GD.

    Parameters
    ----------
    theta : ndarray of shape (d, K)
        Current parameter matrix. Not modified.
    learning_rate : float
        Step size mu.
    grad_fn : callable
        Function that maps a parameter matrix to its gradient, same shape.

    Returns
    -------
    ndarray of shape (d, K)
        Parameter matrix after one GD update.
    """
    # One gradient evaluation, at the current parameter theta.
    grad = grad_fn(theta)

    # Subtract mu * gradient: a new array is returned, so theta is untouched.
    return theta - learning_rate * grad


def momentum_step(theta, previous, learning_rate, beta, grad_fn):
    """Return one lecture Polyak-momentum update.

    The update is

        Theta_{k+1}
          = Theta_k - mu * grad L(Theta_k)
            + beta * (Theta_k - Theta_{k-1}),

    where ``theta`` is Theta_k and ``previous`` is Theta_{k-1}. The last term
    carries part of the previous parameter change forward, which smooths the
    trajectory and can speed up progress in consistent gradient directions.

    The gradient is evaluated at Theta_k, the CURRENT parameter, not at the
    previous parameter. The function calls grad_fn exactly once.

    Parameters
    ----------
    theta : ndarray of shape (d, K)
        Current parameter Theta_k. Not modified.
    previous : ndarray of shape (d, K)
        Previous parameter Theta_{k-1}. Not modified.
    learning_rate : float
        Step size mu.
    beta : float
        Momentum coefficient, e.g. 0.90 in the assignment.
    grad_fn : callable
        Function that maps a parameter matrix to its gradient, same shape.

    Returns
    -------
    ndarray of shape (d, K)
        Parameter matrix after one momentum update.
    """
    # Gradient at the current parameter: this is the required evaluation point.
    grad = grad_fn(theta)

    # Descend by mu * gradient, then add beta times the previous parameter change.
    return theta - learning_rate * grad + beta * (theta - previous)


def nesterov_step(theta, previous, learning_rate, k, grad_fn):
    """Return one lecture Nesterov update, using coefficient (k-1)/(k+2).

    The assignment's Nesterov form first extrapolates to a look-ahead point

        W_k = Theta_k + ((k-1)/(k+2)) * (Theta_k - Theta_{k-1}),

    and then takes a gradient step evaluated at that look-ahead point:

        Theta_{k+1} = W_k - mu * grad L(W_k).

    ``theta`` is Theta_k, ``previous`` is Theta_{k-1}, and ``k`` is the
    1-based update number. At k = 1 the coefficient is (1-1)/(1+2) = 0, so
    W_1 = Theta_1 and the first update coincides with gradient descent.
    Unlike momentum, the gradient here is evaluated at W_k, NOT at theta.

    Parameters
    ----------
    theta : ndarray of shape (d, K)
        Current parameter Theta_k. Not modified.
    previous : ndarray of shape (d, K)
        Previous parameter Theta_{k-1}. Not modified.
    learning_rate : float
        Step size mu.
    k : int
        1-based update number, used to form (k-1)/(k+2).
    grad_fn : callable
        Function that maps a parameter matrix to its gradient, same shape.

    Returns
    -------
    ndarray of shape (d, K)
        Parameter matrix after one Nesterov update.
    """
    # Extrapolation coefficient for this update. Python 3 division is float
    # division, so the result is not truncated to an integer.
    coefficient = (k - 1) / (k + 2)

    # Look-ahead point W_k: current parameter plus a fraction of the last change.
    lookahead = theta + coefficient * (theta - previous)

    # Nesterov evaluates the gradient at the look-ahead point, not at theta.
    grad = grad_fn(lookahead)

    # Apply the ordinary gradient step at the look-ahead point.
    return lookahead - learning_rate * grad
