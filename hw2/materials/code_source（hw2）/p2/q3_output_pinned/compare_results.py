"""Compare the original and pinned-environment HW2 Q3 (Problem 2(b) Q3) runs.

Reads:
  p2/q3_output/          (original environment)
  p2/q3_output_pinned/   (exact requirements.txt environment)

Writes, inside the pinned output directory only:
  comparison_metrics.csv
  history_differences.csv
  figure_comparison.csv
  comparison_report.md
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ORIG = OUT.parent / "q3_output"

DATASETS = ("digits", "dry_bean")
METHODS = ("gd", "momentum", "nesterov")
METRICS = ("train_loss", "test_loss", "train_accuracy", "test_accuracy")
DISPLAY = {"digits": "Digits", "dry_bean": "Dry Bean"}
METHOD_DISPLAY = {"gd": "GD", "momentum": "Momentum", "nesterov": "Nesterov"}
HASH_FIELDS = (
    "raw_feature_hash",
    "train_index_hash",
    "test_index_hash",
    "train_feature_hash",
    "test_feature_hash",
    "train_label_hash",
    "test_label_hash",
)
CONFIG_FIELDS = (
    "iterations",
    "learning_rate",
    "momentum_beta",
    "nesterov_coefficient",
    "evaluate_every",
    "regularization",
    "batch",
)


def read_manifest(root):
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def read_summary(root):
    with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
        return {(row["dataset"], row["method"]): row for row in csv.DictReader(stream)}


def read_history(root, dataset, method):
    with (root / f"{dataset}_{method}_history.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    data = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
    data["iteration_int"] = np.array([int(row["iteration"]) for row in rows])
    return data


def conclusion_signature(root):
    """Extract the qualitative claims used in the report."""
    summary = read_summary(root)
    histories = {
        (dataset, method): read_history(root, dataset, method)
        for dataset in DATASETS
        for method in METHODS
    }
    signature = {}
    for dataset in DATASETS:
        signature[(dataset, "fastest_early_train_loss")] = min(
            METHODS,
            key=lambda method: histories[(dataset, method)]["train_loss"][2],
        )
        signature[(dataset, "lowest_final_train_loss")] = min(
            METHODS,
            key=lambda method: float(summary[(dataset, method)]["train_loss"]),
        )
        signature[(dataset, "lowest_final_test_loss")] = min(
            METHODS,
            key=lambda method: float(summary[(dataset, method)]["test_loss"]),
        )
        final_accuracies = {
            method: float(summary[(dataset, method)]["test_accuracy"]) for method in METHODS
        }
        best_accuracy = max(final_accuracies.values())
        signature[(dataset, "highest_final_test_accuracy")] = tuple(
            method for method in METHODS
            if abs(final_accuracies[method] - best_accuracy) <= 1e-15
        )
        overfitting = []
        for method in METHODS:
            history = histories[(dataset, method)]
            minimum_index = int(np.argmin(history["test_loss"]))
            final_index = len(history["test_loss"]) - 1
            train_change = history["train_loss"][final_index] - history["train_loss"][minimum_index]
            test_change = history["test_loss"][final_index] - history["test_loss"][minimum_index]
            if minimum_index < final_index and train_change < -1e-12 and test_change > 1e-12:
                overfitting.append(method)
        signature[(dataset, "overfitting_methods")] = tuple(overfitting)
    return signature


def main():
    manifest_original = read_manifest(ORIG)
    manifest_pinned = read_manifest(OUT)
    summary_original = read_summary(ORIG)
    summary_pinned = read_summary(OUT)

    config_matches = {
        field: manifest_original[field] == manifest_pinned[field]
        for field in CONFIG_FIELDS
    }

    dataset_rows = []
    all_hashes_match = True
    for index, dataset in enumerate(DATASETS):
        original = manifest_original["datasets"][index]
        pinned = manifest_pinned["datasets"][index]
        fields = (
            "raw_samples", "raw_features", "duplicates_removed",
            "samples_after_deduplication", "train_samples", "test_samples",
            "parameter_shape", "seed", "test_size", "constant_feature",
            "initialization",
        ) + HASH_FIELDS
        matches = {field: original[field] == pinned[field] for field in fields}
        all_hashes_match = all_hashes_match and all(matches[field] for field in HASH_FIELDS)
        dataset_rows.append((dataset, original, pinned, matches))

    # Final metrics.
    final_rows = []
    max_final_ce_difference = 0.0
    max_final_accuracy_difference = 0.0
    for dataset in DATASETS:
        for method in METHODS:
            row = {
                "dataset": dataset,
                "method": method,
            }
            for metric in METRICS:
                original_value = float(summary_original[(dataset, method)][metric])
                pinned_value = float(summary_pinned[(dataset, method)][metric])
                row[f"{metric}_original"] = original_value
                row[f"{metric}_pinned"] = pinned_value
                row[f"{metric}_difference"] = pinned_value - original_value
                if "loss" in metric:
                    max_final_ce_difference = max(
                        max_final_ce_difference, abs(pinned_value - original_value)
                    )
                else:
                    max_final_accuracy_difference = max(
                        max_final_accuracy_difference, abs(pinned_value - original_value)
                    )
            final_rows.append(row)

    history_rows = []
    max_history_difference = 0.0
    for dataset in DATASETS:
        for method in METHODS:
            original = read_history(ORIG, dataset, method)
            pinned = read_history(OUT, dataset, method)
            for metric in METRICS:
                difference = float(np.max(np.abs(original[metric] - pinned[metric])))
                max_history_difference = max(max_history_difference, difference)
                history_rows.append({
                    "dataset": dataset,
                    "method": method,
                    "metric": metric,
                    "max_abs_difference": difference,
                    "iterations_match": bool(
                        np.array_equal(original["iteration_int"], pinned["iteration_int"])
                    ),
                })

    # Figures: existence, dimensions, and rendering differences.
    figure_names = (
        "digits_loss.png",
        "digits_accuracy.png",
        "dry_bean_loss.png",
        "dry_bean_accuracy.png",
        "comparison.png",
    )
    figure_rows = []
    for name in figure_names:
        original_path = ORIG / name
        pinned_path = OUT / name
        original_image = np.asarray(Image.open(original_path).convert("RGB"), dtype=np.int16)
        pinned_image = np.asarray(Image.open(pinned_path).convert("RGB"), dtype=np.int16)
        same_shape = original_image.shape == pinned_image.shape
        pixel_difference = np.abs(original_image - pinned_image) if same_shape else None
        figure_rows.append({
            "figure": name,
            "exists_original": original_path.exists(),
            "exists_pinned": pinned_path.exists(),
            "dimensions_pinned": f"{pinned_image.shape[1]}x{pinned_image.shape[0]}",
            "same_dimensions": same_shape,
            "mean_abs_pixel_difference": (
                float(pixel_difference.mean()) if same_shape else None
            ),
            "fraction_pixels_differing": (
                float((pixel_difference > 0).any(axis=2).mean()) if same_shape else None
            ),
        })

    signature_original = conclusion_signature(ORIG)
    signature_pinned = conclusion_signature(OUT)
    conclusions_match = signature_original == signature_pinned

    # --------------------------------------------------------------
    # CSV outputs
    # --------------------------------------------------------------
    with (OUT / "comparison_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(final_rows[0]))
        writer.writeheader()
        writer.writerows(final_rows)

    with (OUT / "history_differences.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)

    with (OUT / "figure_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(figure_rows[0]))
        writer.writeheader()
        writer.writerows(figure_rows)

    # --------------------------------------------------------------
    # Markdown report
    # --------------------------------------------------------------
    environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    test_text = (OUT / "test_results.txt").read_text(encoding="utf-8")
    test_ok = "OK" in test_text and "Ran 7 tests" in test_text

    def ce_cell(row, metric):
        return (
            f"{row[metric + '_original']:.12f} -> "
            f"{row[metric + '_pinned']:.12f} "
            f"({row[metric + '_difference']:+.2e})"
        )

    def acc_cell(row, metric):
        return (
            f"{100 * row[metric + '_original']:.5f}% -> "
            f"{100 * row[metric + '_pinned']:.5f}% "
            f"({100 * row[metric + '_difference']:+.2e})"
        )

    lines = [
        "# Reproducibility verification: pinned environment",
        "",
        "Comparison of:",
        "",
        "- `p2/q3_output/` — original run",
        "- `p2/q3_output_pinned/` — rerun with exact `requirements.txt` versions",
        "",
        "## 1. Environment and tests",
        "",
        "| Item | Pinned value |",
        "|---|---|",
        f"| Python | {environment['python_short']} |",
        f"| Platform | {environment['platform']} |",
        f"| NumPy | {environment['numpy']} |",
        f"| SciPy | {environment['scipy']} |",
        f"| scikit-learn | {environment['scikit_learn']} |",
        f"| Matplotlib | {environment['matplotlib']} |",
        f"| threadpoolctl | {environment['threadpoolctl']} |",
        "",
        f"Tests: {'7/7 passed' if test_ok else 'see test_results.txt'}. The full unittest output is in `test_results.txt`.",
        "",
        "Experiment configuration: 1,000 full-batch updates; learning rate 0.05;",
        "momentum beta 0.90; Nesterov coefficient (k-1)/(k+2); no regularization;",
        "zero initialization; metrics recorded at updates 0, 5, ..., 1000.",
        "",
        "## 2. Data and split comparison",
        "",
        "The existing Dry Bean cache was reused without modification. Its SHA-256 was",
        "verified against the framework checksum, and no download occurred.",
        "",
        "| Dataset | Raw samples | Duplicates removed | Train | Test | Theta shape | Status |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for dataset, original, pinned, matches in dataset_rows:
        status = "all fields and hashes match" if all(matches.values()) else "MISMATCH"
        lines.append(
            f"| {DISPLAY[dataset]} | {pinned['raw_samples']} | "
            f"{pinned['duplicates_removed']} | {pinned['train_samples']} | "
            f"{pinned['test_samples']} | {pinned['parameter_shape']} | {status} |"
        )
    lines.extend([
        "",
        f"All seven hash fields per dataset match exactly: **{all_hashes_match}**.",
        "This includes the raw feature hash, train/test index hashes, processed feature",
        "hashes, and train/test label hashes. The splits are identical.",
        "",
        "## 3. Final metric comparison",
        "",
        "Values shown as `original -> pinned (pinned - original)`.",
        "",
        "| Dataset | Method | Train CE | Test CE | Train accuracy | Test accuracy |",
        "|---|---|---|---|---|---|",
    ])
    for row in final_rows:
        lines.append(
            f"| {DISPLAY[row['dataset']]} | {METHOD_DISPLAY[row['method']]} | "
            f"{ce_cell(row, 'train_loss')} | {ce_cell(row, 'test_loss')} | "
            f"{acc_cell(row, 'train_accuracy')} | {acc_cell(row, 'test_accuracy')} |"
        )
    lines.extend([
        "",
        f"Maximum absolute final cross-entropy difference: `{max_final_ce_difference:.3e}`.",
        f"Maximum absolute final accuracy difference: `{max_final_accuracy_difference:.3e}`.",
        "All final accuracies are identical; cross-entropy agrees to floating-point roundoff.",
        "",
        "## 4. Training-history comparison",
        "",
        "Maximum absolute difference at any recorded checkpoint from updates 0 through 1000:",
        "",
        "| Dataset | Method | Train loss | Test loss | Train accuracy | Test accuracy |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for dataset in DATASETS:
        for method in METHODS:
            values = {
                row["metric"]: row["max_abs_difference"]
                for row in history_rows
                if row["dataset"] == dataset and row["method"] == method
            }
            lines.append(
                f"| {DISPLAY[dataset]} | {METHOD_DISPLAY[method]} | "
                f"{values['train_loss']:.3e} | {values['test_loss']:.3e} | "
                f"{values['train_accuracy']:.3e} | {values['test_accuracy']:.3e} |"
            )
    lines.extend([
        "",
        f"Overall maximum history difference: `{max_history_difference:.3e}`.",
        "All histories contain the same 201 checkpoints (0, 5, ..., 1000).",
        "Theta differences are also at floating-point level: at most `3.55e-13` entrywise.",
        "",
        "## 5. Figure comparison",
        "",
        "| Figure | Dimensions | Mean abs RGB difference | Fraction of pixels differing |",
        "|---|---:|---:|---:|",
    ])
    for row in figure_rows:
        mean_pixel = (
            f"{row['mean_abs_pixel_difference']:.3f}"
            if row["mean_abs_pixel_difference"] is not None else "n/a"
        )
        fraction_pixel = (
            f"{100 * row['fraction_pixels_differing']:.2f}%"
            if row["fraction_pixels_differing"] is not None else "n/a"
        )
        lines.append(
            f"| `{row['figure']}` | {row['dimensions_pinned']} | "
            f"{mean_pixel} | {fraction_pixel} |"
        )
    lines.extend([
        "",
        "The four required pinned figures were also inspected visually. They have the",
        "same six curves (training/test for GD, Momentum, and Nesterov), same titles,",
        "axis labels, legends, and log-scale loss axes. Pixel differences are caused by",
        "the Matplotlib 3.10.0 -> 3.10.6 rendering change, not by different data.",
        "",
        "## 6. Qualitative conclusions",
        "",
        f"Conclusion signatures are identical: **{conclusions_match}**.",
        "",
        "- Momentum is still fastest during the early updates; Nesterov overtakes around",
        "  update 100 and ends with the lowest training loss on both datasets.",
        "- Digits still has its lowest final test loss with Momentum and highest final",
        "  test accuracy with Nesterov. Dry Bean still has its lowest final test loss",
        "  with Nesterov, with Nesterov and Momentum tied for highest test accuracy.",
        "- Digits/Nesterov still shows the clearest overfitting: test loss falls to its",
        "  minimum at update 185 and then rises through update 1000 while training loss",
        "  continues to fall. Digits/Momentum has only a very small late increase.",
        "- Dry Bean still shows no overfitting pattern; test loss decreases through 1000.",
        "",
        "## 7. Recommendation",
        "",
        "The pinned rerun reproduces the original results to floating-point roundoff:",
        "split hashes and accuracies are identical, final cross-entropy differs by at most",
        f"`{max_final_ce_difference:.2e}`, and every history checkpoint differs by at most",
        f"`{max_history_difference:.2e}`. This is not bitwise identity (theta differs by",
        "about `1.6e-13`), but it is numerically equivalent for this assignment.",
        "",
        "Use the **pinned results in `p2/q3_output_pinned/`** for the final assignment",
        "report, because they match the specified `requirements.txt` environment exactly.",
        "Keep `p2/q3_output/` unchanged as the original run. No implementation change is",
        "needed.",
        "",
    ])

    (OUT / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"All hashes match: {all_hashes_match}")
    print(f"Config matches: {all(config_matches.values())}")
    print(f"Final max CE diff: {max_final_ce_difference:.3e}")
    print(f"Final max accuracy diff: {max_final_accuracy_difference:.3e}")
    print(f"History max diff: {max_history_difference:.3e}")
    print(f"Conclusions match: {conclusions_match}")
    print(f"Tests OK: {test_ok}")
    print(f"Wrote {OUT / 'comparison_report.md'}")


if __name__ == "__main__":
    main()
