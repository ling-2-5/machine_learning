"""Build and verify the Problem 2(b), Question 3 results package.

This script reuses the fixed settings in framework.py, reads the histories and
figures produced by p2/run.py, checks them, and writes report-ready tables and
a short report. It does not modify algorithms.py, framework.py, or run.py.

Run from the code_source folder with:

    python p2/q3_output/build_report.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import framework as fw  # noqa: E402  (path is set up immediately above)

DATASETS = ("digits", "dry_bean")
DISPLAY = {"digits": "Digits", "dry_bean": "Dry Bean"}
METHOD_DISPLAY = {"gd": "GD", "momentum": "Momentum", "nesterov": "Nesterov"}
METRICS = ("train_loss", "test_loss", "train_accuracy", "test_accuracy")
EXPECTED_ITERATIONS = list(range(0, fw.ITERATIONS + 1, fw.EVALUATE_EVERY))

checks = []


def check(label, condition, detail=""):
    """Record one verification result and return its boolean value."""
    passed = bool(condition)
    checks.append((label, passed, detail))
    return passed


def read_history(dataset, method):
    """Read one history CSV into a dictionary of NumPy arrays."""
    path = OUT / f"{dataset}_{method}_history.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def load_manifest():
    with (OUT / "manifest.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def main():
    manifest = load_manifest()

    # ------------------------------------------------------------------
    # 1. Verify the prescribed settings.
    # ------------------------------------------------------------------
    check("manifest iterations = 1000", manifest["iterations"] == fw.ITERATIONS == 1000)
    check("learning rate = 0.05", manifest["learning_rate"] == fw.LEARNING_RATE == 0.05)
    check("momentum beta = 0.90", manifest["momentum_beta"] == fw.MOMENTUM_BETA == 0.90)
    check("metrics recorded every 5 updates", manifest["evaluate_every"] == fw.EVALUATE_EVERY == 5)
    check("no regularization", manifest["regularization"] is None)
    check("full-batch training", manifest["batch"] == "full training set")
    check("Nesterov coefficient (k-1)/(k+2)",
          manifest["nesterov_coefficient"] == "(k-1)/(k+2), k=1,...,1000")

    by_name = {entry["dataset"]: entry for entry in manifest["datasets"]}
    digits = by_name["digits"]
    bean = by_name["dry_bean"]
    check("Digits theta shape [65, 10]", digits["parameter_shape"] == [65, 10])
    check("Dry Bean theta shape [17, 7]", bean["parameter_shape"] == [17, 7])
    check("Digits raw samples = 1797 and no duplicates removed",
          digits["raw_samples"] == 1797 and digits["duplicates_removed"] == 0)
    check("Dry Bean raw samples = 13611 and 68 duplicates removed",
          bean["raw_samples"] == 13611 and bean["duplicates_removed"] == 68)
    check("Dry Bean samples after deduplication = 13543",
          bean["samples_after_deduplication"] == 13543)
    for name, entry in (("Digits", digits), ("Dry Bean", bean)):
        check(f"{name} seed = 666", entry["seed"] == fw.SEED == 666)
        check(f"{name} test fraction = 0.20", entry["test_size"] == fw.TEST_SIZE == 0.20)
        check(f"{name} constant feature appended", entry["constant_feature"] is True)
        check(f"{name} zero initialization", entry["initialization"] == "all zeros; reset before each method")

    # ------------------------------------------------------------------
    # 2. Load histories and check checkpoints / numerical validity.
    # ------------------------------------------------------------------
    histories = {}
    for dataset in DATASETS:
        for method in fw.METHODS:
            history = read_history(dataset, method)
            histories[(dataset, method)] = history
            label = f"{dataset}/{method}"
            check(f"{label}: exactly 201 checkpoints 0,5,...,1000",
                  len(history["iteration"]) == len(EXPECTED_ITERATIONS)
                  and np.array_equal(history["iteration"], np.array(EXPECTED_ITERATIONS)))
            check(f"{label}: all metrics finite",
                  all(np.isfinite(history[key]).all() for key in METRICS))
            check(f"{label}: losses nonnegative",
                  (history["train_loss"] >= 0).all() and (history["test_loss"] >= 0).all())
            check(f"{label}: accuracies in [0, 1]",
                  (history["train_accuracy"] >= 0).all()
                  and (history["train_accuracy"] <= 1).all()
                  and (history["test_accuracy"] >= 0).all()
                  and (history["test_accuracy"] <= 1).all())

    # Verify that each dataset-metric figure has exactly six available series:
    # three methods times the train/test split.
    for dataset in DATASETS:
        for metric in ("loss", "accuracy"):
            series = [
                histories[(dataset, method)][f"{split}_{metric}"]
                for method in fw.METHODS
                for split in ("train", "test")
            ]
            check(f"{dataset} {metric} figure: six complete finite curves",
                  len(series) == 6 and all(len(values) == len(EXPECTED_ITERATIONS) for values in series)
                  and all(np.isfinite(values).all() for values in series))

    # ------------------------------------------------------------------
    # 3. Check that summary.csv matches each history at update 1000.
    # ------------------------------------------------------------------
    with (OUT / "summary.csv").open(newline="", encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    check("summary.csv has six dataset-method rows", len(summary) == 6)

    summary_by_key = {(row["dataset"], row["method"]): row for row in summary}
    max_summary_difference = 0.0
    for dataset in DATASETS:
        for method in fw.METHODS:
            row = summary_by_key[(dataset, method)]
            history = histories[(dataset, method)]
            final_index = len(EXPECTED_ITERATIONS) - 1
            check(f"{dataset}/{method}: summary iteration = 1000",
                  int(row["iteration"]) == 1000)
            for key in METRICS:
                difference = abs(float(row[key]) - float(history[key][final_index]))
                max_summary_difference = max(max_summary_difference, difference)
    check("summary.csv equals history values at update 1000",
          max_summary_difference <= 1e-12, f"max difference {max_summary_difference:.3e}")

    # ------------------------------------------------------------------
    # 4. Check that the required figure files exist and are valid PNG files.
    # ------------------------------------------------------------------
    figure_names = (
        "digits_loss.png",
        "digits_accuracy.png",
        "dry_bean_loss.png",
        "dry_bean_accuracy.png",
    )
    for name in figure_names:
        path = OUT / name
        valid_png = path.exists() and path.stat().st_size > 10_000
        if valid_png:
            valid_png = path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        check(f"figure {name} exists and is a valid nonempty PNG", valid_png)

    # ------------------------------------------------------------------
    # 5. Build report-ready tables from the verified update-1000 values.
    # ------------------------------------------------------------------
    final_rows = []
    for dataset in DATASETS:
        for method in fw.METHODS:
            history = histories[(dataset, method)]
            final_rows.append({
                "dataset": dataset,
                "method": method,
                "train_loss": float(history["train_loss"][-1]),
                "test_loss": float(history["test_loss"][-1]),
                "train_accuracy": float(history["train_accuracy"][-1]),
                "test_accuracy": float(history["test_accuracy"][-1]),
            })

    with (OUT / "results_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(final_rows[0]))
        writer.writeheader()
        writer.writerows(final_rows)

    with (OUT / "results_table_report.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "Dataset", "Method", "Train CE", "Test CE",
            "Train Accuracy (%)", "Test Accuracy (%)",
        ])
        for row in final_rows:
            writer.writerow([
                DISPLAY[row["dataset"]], METHOD_DISPLAY[row["method"]],
                f"{row['train_loss']:.6f}", f"{row['test_loss']:.6f}",
                f"{100 * row['train_accuracy']:.2f}",
                f"{100 * row['test_accuracy']:.2f}",
            ])

    markdown_rows = [
        "| Dataset | Method | Train CE | Test CE | Train Acc. | Test Acc. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in final_rows:
        markdown_rows.append(
            f"| {DISPLAY[row['dataset']]} | {METHOD_DISPLAY[row['method']]} "
            f"| {row['train_loss']:.6f} | {row['test_loss']:.6f} "
            f"| {100 * row['train_accuracy']:.2f}% | {100 * row['test_accuracy']:.2f}% |"
        )
    table_text = "\n".join(markdown_rows)

    # ------------------------------------------------------------------
    # 6. Compute the observations used in the three conceptual answers.
    # ------------------------------------------------------------------
    best_final_train = {}
    best_final_test = {}
    best_final_test_accuracy = {}
    overfit_lines = []

    for dataset in DATASETS:
        train_losses = {
            method: histories[(dataset, method)]["train_loss"][-1] for method in fw.METHODS
        }
        test_losses = {
            method: histories[(dataset, method)]["test_loss"][-1] for method in fw.METHODS
        }
        test_accuracies = {
            method: histories[(dataset, method)]["test_accuracy"][-1] for method in fw.METHODS
        }
        best_final_train[dataset] = min(train_losses, key=train_losses.get)
        best_final_test[dataset] = min(test_losses, key=test_losses.get)
        best_final_test_accuracy[dataset] = max(test_accuracies, key=test_accuracies.get)

        for method in fw.METHODS:
            history = histories[(dataset, method)]
            minimum_index = int(np.argmin(history["test_loss"]))
            final_index = len(EXPECTED_ITERATIONS) - 1
            if minimum_index < final_index:
                train_change = history["train_loss"][-1] - history["train_loss"][minimum_index]
                test_change = history["test_loss"][-1] - history["test_loss"][minimum_index]
                if train_change < 0 and test_change > 0:
                    overfit_lines.append(
                        f"{DISPLAY[dataset]} {METHOD_DISPLAY[method]}: test CE reaches its "
                        f"minimum {history['test_loss'][minimum_index]:.6f} at update "
                        f"{int(history['iteration'][minimum_index])}, then rises by "
                        f"{test_change:.6f} by update 1000 while training CE continues "
                        f"to fall by {-train_change:.6f}."
                    )

    # ------------------------------------------------------------------
    # 7. Write the verification report and the short report.
    # ------------------------------------------------------------------
    failed = [item for item in checks if not item[1]]
    verification_lines = [
        "HW2 Problem 2(b), Question 3: verification report",
        "=" * 58,
        "",
        f"Checks run: {len(checks)}",
        f"Checks passed: {len(checks) - len(failed)}",
        f"Checks failed: {len(failed)}",
        f"Maximum |summary.csv - history at update 1000|: {max_summary_difference:.3e}",
        "",
    ]
    for label, passed, detail in checks:
        suffix = f" ({detail})" if detail else ""
        verification_lines.append(f"[{'PASS' if passed else 'FAIL'}] {label}{suffix}")
    verification_lines.append("")
    (OUT / "verification_report.txt").write_text("\n".join(verification_lines), encoding="utf-8")

    report_lines = [
        "# HW2 Problem 2(b), Question 3: GD, Momentum, and Nesterov",
        "",
        "This package contains the required experiment for Problem 2(b), Question 3.",
        "The fixed settings were not changed.",
        "",
        "## Prescribed settings",
        "",
        f"- Datasets: Digits and Dry Bean; updates T = {fw.ITERATIONS}; full-batch training.",
        f"- Learning rate mu = {fw.LEARNING_RATE}; momentum beta = {fw.MOMENTUM_BETA}; "
        "Nesterov coefficient (k-1)/(k+2).",
        "- Initialization: all-zero parameter matrix, reset independently for each method.",
        f"- Metrics recorded after completed updates 0, {fw.EVALUATE_EVERY}, ..., 1000.",
        "- Standardization uses training-set statistics only; a constant feature is appended.",
        "",
        "## Results after exactly 1,000 updates",
        "",
        table_text,
        "",
        "Raw values are in `results_table.csv`; the formatted version is",
        "`results_table_report.csv`.",
        "",
        "## Figures",
        "",
        "- `digits_loss.png`: training and test cross-entropy for all three methods (log scale).",
        "- `digits_accuracy.png`: training and test accuracy for all three methods.",
        "- `dry_bean_loss.png`: training and test cross-entropy for all three methods (log scale).",
        "- `dry_bean_accuracy.png`: training and test accuracy for all three methods.",
        "- `comparison.png`: combined overview generated by the framework.",
        "",
        "Each of the four required figures contains six curves: three methods times",
        "the training/test split.",
        "",
        "## Answers to the three conceptual questions",
        "",
        "### (i) Which method reduces the training loss faster?",
        "",
        "Momentum reduces the training loss fastest during the first few dozen updates",
        "on both datasets. For example, at update 10 the Digits training losses are",
        "GD 1.5674, Momentum 0.6113, and Nesterov 1.0873; on Dry Bean they are",
        "GD 1.4493, Momentum 0.8788, and Nesterov 1.1715. By about update 100,",
        "Nesterov overtakes the other methods, and it ends with the lowest training",
        "loss on both datasets (Digits 0.002176, Dry Bean 0.209742). Thus momentum",
        "is fastest initially, while Nesterov gives the fastest sustained reduction",
        "and the lowest final training loss.",
        "",
        "### (ii) Which method has the lowest test loss, and which has the highest test accuracy at the end? Is the method with the lowest training loss also best on the test set?",
        "",
        "On Digits, Momentum has the lowest final test loss (0.115559), while",
        "Nesterov has the highest final test accuracy (96.94%, versus 96.67% for",
        "Momentum and 95.83% for GD). On Dry Bean, Nesterov has the lowest final",
        "test loss (0.218661) and ties Momentum for the highest test accuracy",
        "(92.17% each). Nesterov has the lowest training loss on both datasets,",
        "but it is not uniformly best on the test set: on Digits, Momentum has the",
        "lower test loss, and Nesterov's slightly higher accuracy comes with a",
        "noticeably higher test loss. The ranking by training loss therefore does",
        "not fully determine the test ranking.",
        "",
        "### (iii) Does any method's training loss keep decreasing while its test loss increases? Explain why this would suggest overfitting. If you do not observe this on a dataset, say so.",
        "",
    ]
    if overfit_lines:
        report_lines.extend(line for line in overfit_lines)
        report_lines.extend([
            "",
            "On Digits, Nesterov shows this pattern most clearly: after its test",
            "loss minimum it continues fitting the training set while test loss",
            "rises. This is evidence of overfitting, because lower training loss",
            "is no longer accompanied by better performance on unseen data; the",
            "extra capacity or optimization progress is fitting training-specific",
            "noise rather than generalizable structure. Momentum shows only a very",
            "small late increase on Digits (about 0.0007). On Dry Bean, none of the",
            "three methods shows this pattern: test loss decreases through update",
            "1000, so there is no evidence of overfitting in these runs.",
        ])
    else:
        report_lines.append("No method shows a sustained increase in test loss while training loss decreases.")

    report_lines.extend([
        "",
        "## Note on scope",
        "",
        "These are the three questions in Problem 2(b), Question 3. They are not the",
        "separate overfitting problem numbered Problem 3 in the assignment.",
        "",
        "## Verification",
        "",
        f"All {len(checks)} automated checks are listed in `verification_report.txt`.",
        f"Failed checks: {len(failed)}. The maximum discrepancy between `summary.csv`",
        f"and the histories at update 1000 is {max_summary_difference:.3e}.",
        "",
    ])
    (OUT / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    # Print the verification summary and the report-ready table.
    print("\n".join(verification_lines))
    print(table_text)
    print()
    print(f"Wrote {OUT / 'results_table.csv'}")
    print(f"Wrote {OUT / 'results_table_report.csv'}")
    print(f"Wrote {OUT / 'report.md'}")
    print(f"Wrote {OUT / 'verification_report.txt'}")

    if failed:
        raise SystemExit(f"{len(failed)} verification check(s) failed")


if __name__ == "__main__":
    main()
