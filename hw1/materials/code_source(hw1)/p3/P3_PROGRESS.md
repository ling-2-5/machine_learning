# P3 Progress — Robust Linear Regression

## Completed

- **3(c)(1) Least-squares estimate** — `least_squares` implemented.
  - Uses `training_arrays(X, y)` then `np.linalg.lstsq(X, y, rcond=None)`.
  - No explicit `(XᵀX)⁻¹`. Returns `theta` of shape `(d,) = (50,)`.

## Modified files

- `p3.py` — only the `least_squares` function (p3.py:25–35) was changed.
  Nothing else was touched.

## Data

- `data/X.npy` → shape `(1000, 50)`, float64
- `data/y.npy` → shape `(1000, 1)`, float64
- `data/theta_star.npy` → shape `(50, 1)`, float64

## Numerical results

- `||theta_LS - theta*||_2 = 59.513636482981454`
- Large error expected: least squares is not robust to the sparse outliers `ε2`.

## Remaining tasks

- **TODO 2** `huber_loss` (p3.py:36) — SUM of shifted Huber functions.
- **TODO 3** `huber_gradient` (p3.py:46) — `X^T h_mu'(X theta - y)`, no division by n.
- **TODO 4** `gradient_checks` (p3.py:54) — Taylor + central finite differences,
  sum vs mean comparison, 15 required dict keys.
- Then run the full baseline and report Huber GD results.

## Important instructions / gotchas

- Objective is a **SUM**, not a mean, of shifted Huber functions.
- The handout's `h_mu(0) = mu/2` — include the additive constant.
  (Likely `h_mu(r) = r²/2 + mu/2` for `|r| ≤ mu`, and
  `mu|r| - mu²/2 + mu/2` for `|r| > mu`; **confirm against handout before finalizing**.)
- Gradient descent is already supplied in `gradient_descent` (p3.py:84); it calls
  `huber_loss` and `huber_gradient`, so those must be implemented before a full run.
- Required baseline settings: `mu=1e-5`, `alpha=0.001`, `T=1000`,
  init `np.random.default_rng(0).standard_normal(d)`. Record `T+1 = 1001` states.
- **Do not** use `theta_star.npy` in fitting or for stopping; it is evaluation-only.
- Do not modify unrelated parts (loading, GD loop, plotting, CSV/JSON export).
- Run commands: `python p3.py --verify-only` then `python p3.py`.

## Open item for next session

- The exact shifted-Huber formula should be confirmed from the handout
  `DDA5001_HW1.pdf`. Reading that PDF was not permitted in the last session;
  ask the user to grant access or paste the definition.
