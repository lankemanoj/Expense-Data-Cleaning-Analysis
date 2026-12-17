from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def read_data():
    with (BASE_DIR / "study_hours.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    study_hours = np.array([float(row["study_hours"]) for row in rows], dtype=float)
    quiz_marks = np.array([float(row["quiz_marks"]) for row in rows], dtype=float)
    return rows, study_hours, quiz_marks

def safe_correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def gradient_descent(x, y, learning_rate, iterations=200):
    x_mean, x_std = np.mean(x), np.std(x)
    y_mean, y_std = np.mean(y), np.std(y)
    if x_std == 0 or y_std == 0:
        raise ValueError("Gradient descent requires non-constant input and target values.")

    x_scaled = (x - x_mean) / x_std
    y_scaled = (y - y_mean) / y_std
    weight, bias = 0.0, 0.0
    losses = []

    for _ in range(iterations):
        predictions = weight * x_scaled + bias
        errors = predictions - y_scaled
        losses.append(float(np.mean(errors ** 2)))
        dw = float(2 * np.mean(errors * x_scaled))
        db = float(2 * np.mean(errors))
        weight -= learning_rate * dw
        bias -= learning_rate * db

    final_loss = float(np.mean((weight * x_scaled + bias - y_scaled) ** 2))
    return weight, bias, losses, final_loss

def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)

def main():
    _, hours, marks = read_data()
    report = [
        "WEEK 2: STUDY-TIME STATISTICS",
        f"Study hours: {hours.tolist()}",
        f"Quiz marks: {marks.tolist()}",
        f"Mean study hours: {np.mean(hours):.4f}",
        f"Median study hours: {np.median(hours):.4f}",
        f"Population variance (ddof=0): {np.var(hours, ddof=0):.4f}",
        f"Sample variance (ddof=1): {np.var(hours, ddof=1):.4f}",
        f"Population standard deviation: {np.std(hours, ddof=0):.4f}",
        f"Sample standard deviation: {np.std(hours, ddof=1):.4f}",
        f"Dot product (hours · marks): {np.dot(hours, marks):.4f}",
        f"Sample covariance (hours, marks): {np.cov(hours, marks, ddof=1)[0, 1]:.4f}",
        f"Pearson correlation: {safe_correlation(hours, marks):.6f}",
        "",
        "GRADIENT DESCENT (standardized x and y; MSE loss)",
    ]

    curves = {}
    for rate in (0.01, 0.1):
        weight, bias, losses, final_loss = gradient_descent(hours, marks, rate)
        curves[rate] = losses
        report.append(
            f"Learning rate {rate}: final weight={weight:.6f}, "
            f"bias={bias:.6f}, final loss={final_loss:.8f}"
        )

    outlier_hours = hours.copy()
    outlier_hours[-1] = 25.0
    write_csv(
        OUTPUT_DIR / "outlier_comparison.csv",
        ["case", "mean", "median", "population_variance"],
        [
            ["Original", float(np.mean(hours)), float(np.median(hours)), float(np.var(hours, ddof=0))],
            ["With 25.0-hour outlier", float(np.mean(outlier_hours)),
             float(np.median(outlier_hours)), float(np.var(outlier_hours, ddof=0))],
        ],
    )
    report.extend([
        "",
        "OUTLIER TEST (replace 5.0 with 25.0)",
        f"Original mean={np.mean(hours):.4f}, median={np.median(hours):.4f}, population variance={np.var(hours):.4f}",
        f"With outlier mean={np.mean(outlier_hours):.4f}, median={np.median(outlier_hours):.4f}, population variance={np.var(outlier_hours):.4f}",
        "",
        "CONSTANT-VECTOR TEST",
        f"Constant vector: {[5.0] * 8}",
        f"Mean={np.mean(np.full(8, 5.0)):.4f}, variance={np.var(np.full(8, 5.0)):.4f}, standard deviation={np.std(np.full(8, 5.0)):.4f}",
        "Correlation: undefined (division by zero because one vector has zero standard deviation).",
    ])

    plt.figure(figsize=(9, 5.5))
    for rate, losses in curves.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gradient_descent_loss.png", dpi=160)
    plt.savefig(OUTPUT_DIR / "gradient_descent_loss.svg")
    plt.close()

    (OUTPUT_DIR / "analysis_output.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"Saved graph: {OUTPUT_DIR / 'gradient_descent_loss.png'}")
    print(f"Saved vector graph: {OUTPUT_DIR / 'gradient_descent_loss.svg'}")
    print(f"Saved outlier comparison: {OUTPUT_DIR / 'outlier_comparison.csv'}")

if __name__ == "__main__":
    main()
