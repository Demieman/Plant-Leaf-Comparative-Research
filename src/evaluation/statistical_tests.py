
from pathlib import Path
from itertools import combinations

import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
PREDICTIONS_FILE = RESULTS_DIR / "test_predictions.csv"


def holm_correction(p_values):
    """Apply Holm-Bonferroni correction to multiple p-values."""
    count = len(p_values)
    order = sorted(
        range(count),
        key=lambda index: p_values[index]
    )

    adjusted = [0.0] * count
    running_max = 0.0

    for rank, index in enumerate(order):
        corrected = (count - rank) * p_values[index]
        running_max = max(running_max, corrected)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


def mcnemar_exact(correct_a, correct_b):
    """
    Exact two-sided McNemar test using the discordant pairs.
    """
    a_only_correct = int((correct_a & ~correct_b).sum())
    b_only_correct = int((~correct_a & correct_b).sum())

    discordant = a_only_correct + b_only_correct

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = binomtest(
            a_only_correct,
            n=discordant,
            p=0.5,
            alternative="two-sided",
        ).pvalue

    return a_only_correct, b_only_correct, discordant, p_value


def main():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTIONS_FILE}"
        )

    df = pd.read_csv(PREDICTIONS_FILE)

    required_columns = [
        "actual_class",
        "CNN",
        "MobileNetV2",
        "ViT",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Prediction data contains missing values.")

    actual = df["actual_class"]

    model_names = ["CNN", "MobileNetV2", "ViT"]

    correctness = {
        name: (df[name] == actual)
        for name in model_names
    }

    rows = []

    for model_a, model_b in combinations(model_names, 2):
        a_only, b_only, discordant, p_value = mcnemar_exact(
            correctness[model_a],
            correctness[model_b],
        )

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "model_a_only_correct": a_only,
            "model_b_only_correct": b_only,
            "discordant_pairs": discordant,
            "raw_p_value": p_value,
        })

    adjusted_p_values = holm_correction([
        row["raw_p_value"] for row in rows
    ])

    for row, adjusted in zip(rows, adjusted_p_values):
        row["holm_adjusted_p_value"] = adjusted
        row["significant_at_0.05"] = adjusted < 0.05

    results = pd.DataFrame(rows)

    output_file = RESULTS_DIR / "mcnemar_test_results.csv"
    results.to_csv(output_file, index=False)

    print("=" * 70)
    print("McNEMAR EXACT TEST WITH HOLM CORRECTION")
    print("=" * 70)

    print("Number of test images:", len(df))
    print("\nResults:")
    print(results.to_string(index=False))

    print("\nInterpretation:")
    for _, row in results.iterrows():
        if row["significant_at_0.05"]:
            conclusion = "Statistically significant difference"
        else:
            conclusion = "No statistically significant difference"

        print(
            f"{row['model_a']} vs {row['model_b']}: "
            f"{conclusion} "
            f"(adjusted p = "
            f"{row['holm_adjusted_p_value']:.6f})"
        )

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
