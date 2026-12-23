# Reproducibility verification: pinned environment

Comparison of:

- `p2/q3_output/` — original run
- `p2/q3_output_pinned/` — rerun with exact `requirements.txt` versions

## 1. Environment and tests

| Item | Pinned value |
|---|---|
| Python | 3.13.5 |
| Platform | Windows-11-10.0.26200-SP0 |
| NumPy | 2.2.6 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |
| Matplotlib | 3.10.6 |
| threadpoolctl | 3.7.0 |

Tests: 7/7 passed. The full unittest output is in `test_results.txt`.

Experiment configuration: 1,000 full-batch updates; learning rate 0.05;
momentum beta 0.90; Nesterov coefficient (k-1)/(k+2); no regularization;
zero initialization; metrics recorded at updates 0, 5, ..., 1000.

## 2. Data and split comparison

The existing Dry Bean cache was reused without modification. Its SHA-256 was
verified against the framework checksum, and no download occurred.

| Dataset | Raw samples | Duplicates removed | Train | Test | Theta shape | Status |
|---|---:|---:|---:|---:|---|---|
| Digits | 1797 | 0 | 1437 | 360 | [65, 10] | all fields and hashes match |
| Dry Bean | 13611 | 68 | 10834 | 2709 | [17, 7] | all fields and hashes match |

All seven hash fields per dataset match exactly: **True**.
This includes the raw feature hash, train/test index hashes, processed feature
hashes, and train/test label hashes. The splits are identical.

## 3. Final metric comparison

Values shown as `original -> pinned (pinned - original)`.

| Dataset | Method | Train CE | Test CE | Train accuracy | Test accuracy |
|---|---|---|---|---|---|
| Digits | GD | 0.122606084847 -> 0.122606084847 (+0.00e+00) | 0.157478051077 -> 0.157478051077 (+0.00e+00) | 97.91232% -> 97.91232% (+0.00e+00) | 95.83333% -> 95.83333% (+0.00e+00) |
| Digits | Momentum | 0.029333312493 -> 0.029333312493 (-6.94e-18) | 0.115558791019 -> 0.115558791019 (-1.39e-16) | 99.86082% -> 99.86082% (+0.00e+00) | 96.66667% -> 96.66667% (+0.00e+00) |
| Digits | Nesterov | 0.002175917069 -> 0.002175917069 (-2.21e-17) | 0.167670438996 -> 0.167670438996 (-1.72e-15) | 100.00000% -> 100.00000% (+0.00e+00) | 96.94444% -> 96.94444% (+0.00e+00) |
| Dry Bean | GD | 0.311314621952 -> 0.311314621952 (+0.00e+00) | 0.312644211368 -> 0.312644211368 (-5.55e-17) | 91.74820% -> 91.74820% (+0.00e+00) | 91.39904% -> 91.39904% (+0.00e+00) |
| Dry Bean | Momentum | 0.219240751624 -> 0.219240751624 (+8.33e-17) | 0.227494170215 -> 0.227494170215 (+0.00e+00) | 92.43124% -> 92.43124% (+0.00e+00) | 92.17423% -> 92.17423% (+0.00e+00) |
| Dry Bean | Nesterov | 0.209741757253 -> 0.209741757253 (-8.33e-17) | 0.218660884421 -> 0.218660884421 (-8.33e-17) | 92.52354% -> 92.52354% (+0.00e+00) | 92.17423% -> 92.17423% (+0.00e+00) |

Maximum absolute final cross-entropy difference: `1.721e-15`.
Maximum absolute final accuracy difference: `0.000e+00`.
All final accuracies are identical; cross-entropy agrees to floating-point roundoff.

## 4. Training-history comparison

Maximum absolute difference at any recorded checkpoint from updates 0 through 1000:

| Dataset | Method | Train loss | Test loss | Train accuracy | Test accuracy |
|---|---|---:|---:|---:|---:|
| Digits | GD | 2.220e-16 | 1.110e-16 | 0.000e+00 | 0.000e+00 |
| Digits | Momentum | 2.220e-16 | 1.804e-16 | 0.000e+00 | 0.000e+00 |
| Digits | Nesterov | 5.768e-17 | 2.609e-15 | 0.000e+00 | 0.000e+00 |
| Dry Bean | GD | 4.441e-16 | 3.331e-16 | 0.000e+00 | 0.000e+00 |
| Dry Bean | Momentum | 5.551e-16 | 4.441e-16 | 0.000e+00 | 0.000e+00 |
| Dry Bean | Nesterov | 1.110e-16 | 3.053e-16 | 0.000e+00 | 0.000e+00 |

Overall maximum history difference: `2.609e-15`.
All histories contain the same 201 checkpoints (0, 5, ..., 1000).
Theta differences are also at floating-point level: at most `3.55e-13` entrywise.

## 5. Figure comparison

| Figure | Dimensions | Mean abs RGB difference | Fraction of pixels differing |
|---|---:|---:|---:|
| `digits_loss.png` | 1170x684 | 4.081 | 6.00% |
| `digits_accuracy.png` | 1170x684 | 3.147 | 4.25% |
| `dry_bean_loss.png` | 1170x684 | 2.825 | 4.30% |
| `dry_bean_accuracy.png` | 1170x684 | 2.212 | 3.51% |
| `comparison.png` | 2340x1440 | 2.813 | 4.47% |

The four required pinned figures were also inspected visually. They have the
same six curves (training/test for GD, Momentum, and Nesterov), same titles,
axis labels, legends, and log-scale loss axes. Pixel differences are caused by
the Matplotlib 3.10.0 -> 3.10.6 rendering change, not by different data.

## 6. Qualitative conclusions

Conclusion signatures are identical: **True**.

- Momentum is still fastest during the early updates; Nesterov overtakes around
  update 100 and ends with the lowest training loss on both datasets.
- Digits still has its lowest final test loss with Momentum and highest final
  test accuracy with Nesterov. Dry Bean still has its lowest final test loss
  with Nesterov, with Nesterov and Momentum tied for highest test accuracy.
- Digits/Nesterov still shows the clearest overfitting: test loss falls to its
  minimum at update 185 and then rises through update 1000 while training loss
  continues to fall. Digits/Momentum has only a very small late increase.
- Dry Bean still shows no overfitting pattern; test loss decreases through 1000.

## 7. Recommendation

The pinned rerun reproduces the original results to floating-point roundoff:
split hashes and accuracies are identical, final cross-entropy differs by at most
`1.72e-15`, and every history checkpoint differs by at most
`2.61e-15`. This is not bitwise identity (theta differs by
about `1.6e-13`), but it is numerically equivalent for this assignment.

Use the **pinned results in `p2/q3_output_pinned/`** for the final assignment
report, because they match the specified `requirements.txt` environment exactly.
Keep `p2/q3_output/` unchanged as the original run. No implementation change is
needed.
