"""Numerical checks required by HW2 Problem 2(b), Question 2.

This script reuses the data and implementations from test_p2.py and
algorithms.py. It reports:

  1. The analytic gradient from Problem 2(a) versus central finite differences.
  2. One GD, momentum, and Nesterov update using the test gradient G(A) = 2A.

Run from the code_source folder with:

    python p2/check_results.py
"""

import numpy as np

import algorithms as alg
import test_p2


def print_matrix(label, matrix, precision=10):
    """Print a matrix in a fixed, report-friendly format."""
    text = np.array2string(
        matrix,
        precision=precision,
        suppress_small=False,
        floatmode="fixed",
        max_line_width=200,
    )
    print(f"{label} (shape {matrix.shape}):")
    print(text)
    print()


def main():
    # Reuse the exact arrays defined by test_p2.CoreChecks.setUp().
    case = test_p2.CoreChecks()
    case.setUp()
    X, Y, theta = case.X, case.Y, case.theta

    print("=" * 78)
    print("HW2 Problem 2(b), Question 2: numerical verification report")
    print("=" * 78)
    print()
    print("Data reused from p2/test_p2.py (CoreChecks.setUp):")
    print_matrix("X", X)
    print_matrix("Y (one-hot labels)", Y)
    print_matrix("Theta", theta)

    # ------------------------------------------------------------------
    # 1. Gradient check: analytic gradient versus central differences.
    # ------------------------------------------------------------------
    print("-" * 78)
    print("1. Gradient check: analytic gradient versus central finite differences")
    print("-" * 78)
    print()
    print("For each entry Theta_ij, compute")
    print("  [L(Theta with Theta_ij + 1e-6) - L(Theta with Theta_ij - 1e-6)] / (2e-6).")
    print()

    epsilon = 1e-6
    analytic = alg.gradient(theta, X, Y)
    numerical = np.zeros_like(theta)

    for index in np.ndindex(theta.shape):
        plus = theta.copy()
        minus = theta.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical[index] = (
            alg.cross_entropy(X @ plus, Y)
            - alg.cross_entropy(X @ minus, Y)
        ) / (2.0 * epsilon)

    print_matrix("Analytic gradient grad_Theta L", analytic)
    print_matrix("Numerical gradient from central differences", numerical)

    largest_difference = float(np.max(np.abs(analytic - numerical)))
    close = np.allclose(analytic, numerical, rtol=1e-6, atol=1e-8)

    print(f"Largest absolute difference: {largest_difference:.6e}")
    print(f"Analytic gradient row sums (should be zero): {analytic.sum(axis=1)}")
    print(f"Are the two gradient matrices close? {'YES' if close else 'NO'}")
    print()
    print("Explanation: the largest entrywise difference is far below the 1e-6")
    print("scale of the finite-difference step. The analytic gradient, derived as")
    print("(1/n) X^T (Q - L), therefore agrees with the numerical derivative.")
    print()

    # ------------------------------------------------------------------
    # 2. One update of each accelerated method using G(A) = 2A.
    # ------------------------------------------------------------------
    print("-" * 78)
    print("2. One update check using the test gradient G(A) = 2A")
    print("-" * 78)
    print()
    learning_rate = 0.05
    beta = 0.90
    k = 3
    previous = theta - 0.02

    print(f"Current parameter Theta_k = Theta (shown above)")
    print_matrix("Previous parameter Theta_(k-1) = Theta - 0.02", previous)
    print(f"Settings: learning_rate mu = {learning_rate}, beta = {beta}, k = {k}")
    print("Test gradient used for this section only: G(A) = 2A.")
    print()

    def make_recorder():
        """Return a list to collect evaluation points and a G(A) = 2A function."""
        points = []

        def grad_fn(point):
            points.append(point.copy())
            return 2.0 * point

        return points, grad_fn

    # GD: gradient evaluated at Theta_k.
    gd_points, gd_grad = make_recorder()
    gd_actual = alg.gd_step(theta, learning_rate, gd_grad)
    gd_expected = theta - learning_rate * (2.0 * theta)

    print("GD")
    print("  Formula: Theta_(k+1) = Theta_k - mu * G(Theta_k)")
    print(f"  Number of gradient evaluations: {len(gd_points)}")
    print_matrix("  (i) Point where G is evaluated (current Theta_k)", gd_points[0])
    print_matrix("  (ii) Parameter after one GD update", gd_actual)
    print(f"  Max |actual - formula|: {np.max(np.abs(gd_actual - gd_expected)):.6e}")
    print()

    # Momentum: gradient evaluated at Theta_k, not Theta_(k-1).
    momentum_points, momentum_grad = make_recorder()
    momentum_actual = alg.momentum_step(
        theta, previous, learning_rate, beta, momentum_grad
    )
    momentum_expected = (
        theta
        - learning_rate * (2.0 * theta)
        + beta * (theta - previous)
    )

    print("Momentum")
    print("  Formula: Theta_(k+1) = Theta_k - mu * G(Theta_k)")
    print("                        + beta * (Theta_k - Theta_(k-1))")
    print(f"  Number of gradient evaluations: {len(momentum_points)}")
    print_matrix("  (i) Point where G is evaluated (current Theta_k)", momentum_points[0])
    print_matrix("  (ii) Parameter after one momentum update", momentum_actual)
    print(f"  Max |actual - formula|: {np.max(np.abs(momentum_actual - momentum_expected)):.6e}")
    print()

    # Nesterov: gradient evaluated at the look-ahead point W_k, not Theta_k.
    coefficient = (k - 1) / (k + 2)
    lookahead = theta + coefficient * (theta - previous)
    nesterov_points, nesterov_grad = make_recorder()
    nesterov_actual = alg.nesterov_step(
        theta, previous, learning_rate, k, nesterov_grad
    )
    nesterov_expected = lookahead - learning_rate * (2.0 * lookahead)

    print("Nesterov")
    print("  Formula: W_k = Theta_k + ((k-1)/(k+2)) * (Theta_k - Theta_(k-1))")
    print("           Theta_(k+1) = W_k - mu * G(W_k)")
    print(f"  Coefficient (k-1)/(k+2) at k={k}: {coefficient:.6f}")
    print(f"  Number of gradient evaluations: {len(nesterov_points)}")
    print_matrix("  (i) Point where G is evaluated (look-ahead W_k)", nesterov_points[0])
    print_matrix("  (ii) Parameter after one Nesterov update", nesterov_actual)
    print(f"  Max |evaluated point - look-ahead formula|: "
          f"{np.max(np.abs(nesterov_points[0] - lookahead)):.6e}")
    print(f"  Max |actual - formula|: {np.max(np.abs(nesterov_actual - nesterov_expected)):.6e}")
    print()

    print("Explanation: GD and momentum both evaluate G at the current Theta_k,")
    print("because both formulas use the gradient at the current parameter.")
    print("Nesterov first extrapolates to W_k and evaluates G there, because it")
    print("takes a look-ahead step before applying the gradient update.")
    print()

    # ------------------------------------------------------------------
    # Compact pass/fail summary.
    # ------------------------------------------------------------------
    gradient_ok = close
    updates_ok = all(
        np.allclose(actual, expected, rtol=0.0, atol=1e-14)
        for actual, expected in (
            (gd_actual, gd_expected),
            (momentum_actual, momentum_expected),
            (nesterov_actual, nesterov_expected),
        )
    )
    evaluation_points_ok = (
        len(gd_points) == len(momentum_points) == len(nesterov_points) == 1
        and np.array_equal(gd_points[0], theta)
        and np.array_equal(momentum_points[0], theta)
        and np.allclose(nesterov_points[0], lookahead, rtol=0.0, atol=1e-14)
    )

    print("=" * 78)
    print("Summary")
    print("=" * 78)
    print(f"Gradient agrees with central differences: {'PASS' if gradient_ok else 'FAIL'}")
    print(f"Update outputs agree with the stated formulas: {'PASS' if updates_ok else 'FAIL'}")
    print(f"One gradient evaluation at the correct point per method: "
          f"{'PASS' if evaluation_points_ok else 'FAIL'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
