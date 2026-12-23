"""Print Legendre least-squares coefficients for K=2 and K=4.

This script reuses the prescribed data-generation code in framework.py. It
does not create a new dataset, change the seed, or change the fixed experiment
settings. The full experiment in run.py is left unchanged.
"""

import numpy as np

from algorithms import fit_polynomial
from framework import generate_random_bank, generate_trial

# Use the same fixed random bank as the experiment, then select one trial and
# one generated label column for this coefficient demonstration.
TRIAL = 0
N = 120
LABEL_COLUMN = 0  # Q_g = 1, sigma^2 = 0.1 in the framework's label ordering

# Degrees whose coefficients are requested. K is the polynomial degree, so the
# model uses K+1 raw Legendre basis functions L_0(x), ..., L_K(x).
DEGREES = (2, 4)


def main():
    # generate_random_bank() uses framework.SEED = 666 and returns the fixed
    # x, noise, target-coefficient bank, and target normalizers.
    x, epsilon, a, normalizers = generate_random_bank()

    # generate_trial() builds the raw Legendre design matrix using legvander.
    # Its columns are L_0(x), ..., L_50(x), so slicing :K+1 gives the requested
    # degree-K design matrix without changing the generated data.
    design, labels, _ = generate_trial(
        x[TRIAL], epsilon[TRIAL], a[TRIAL], normalizers
    )

    # Use the first N generated samples and one label column. label column 0
    # corresponds to target degree Q_g = 1 with noise variance 0.1.
    y = labels[:N, LABEL_COLUMN]

    print("Legendre least-squares coefficient demonstration")
    print(f"trial={TRIAL}, N={N}, label column={LABEL_COLUMN}")
    print(f"full design shape={design.shape}, selected labels shape={y.shape}")
    print()

    for degree in DEGREES:
        # Column k of this slice contains L_k(x_i). Including column 0 gives
        # the constant basis function L_0(x) = 1.
        selected_design = design[:N, :degree + 1]

        # fit_polynomial uses np.linalg.lstsq and returns coefficients in the
        # raw Legendre basis, with shape (degree+1,).
        coefficients = fit_polynomial(selected_design, y)

        print(f"K={degree}: design shape={selected_design.shape}, "
              f"coefficient shape={coefficients.shape}")
        np.set_printoptions(precision=12, suppress=False, linewidth=200)
        print("coefficients [L_0, ..., L_K]:")
        print(coefficients)
        for index, value in enumerate(coefficients):
            print(f"  L_{index}: {value:+.12f}")
        print()


if __name__ == "__main__":
    main()
