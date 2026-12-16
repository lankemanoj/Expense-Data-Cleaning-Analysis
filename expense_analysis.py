from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "expenses.csv"
CLEAN_FILE = BASE_DIR / "clean.csv"
TOTALS_FILE = BASE_DIR / "category_totals.csv"
CHART_FILE = BASE_DIR / "expense_chart.png"

def clean_data(data):
    """Return a cleaned copy of the expense data."""
    df = data.copy()
    required = ["Date", "Category", "Amount", "Description"]
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df.drop_duplicates().copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Category"] = df["Category"].astype("string").str.strip()
    df["Category"] = df["Category"].replace("", pd.NA).fillna("Unknown")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

    # Negative expenses are invalid for this simple expense dataset.
    df.loc[df["Amount"] < 0, "Amount"] = np.nan
    if df["Amount"].notna().any():
        median_amount = float(df["Amount"].median())
        df["Amount"] = df["Amount"].fillna(median_amount)
    else:
        df["Amount"] = df["Amount"].fillna(0)

    if df["Date"].notna().any():
        date_mode = df["Date"].mode()
        fill_date = date_mode.iloc[0] if not date_mode.empty else pd.Timestamp("2000-01-01")
        df["Date"] = df["Date"].fillna(fill_date)
    else:
        df["Date"] = df["Date"].fillna(pd.Timestamp("2000-01-01"))

    df["Description"] = df["Description"].fillna("Not provided").astype(str).str.strip()
    df.loc[df["Description"] == "", "Description"] = "Not provided"
    df["Amount"] = df["Amount"].round(2)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)

def category_totals(cleaned):
    if cleaned.empty:
        return pd.DataFrame(columns=["Category", "Amount"])
    return (cleaned.groupby("Category", as_index=False)["Amount"]
            .sum().sort_values("Category").reset_index(drop=True))

def run_analysis():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE.name}")
    original = pd.read_csv(INPUT_FILE)
    cleaned = clean_data(original)
    totals = category_totals(cleaned)

    cleaned.to_csv(CLEAN_FILE, index=False)
    totals.to_csv(TOTALS_FILE, index=False)

    if not totals.empty:
        plt.figure(figsize=(9, 5))
        bars = plt.bar(totals["Category"], totals["Amount"])
        plt.title("Category-wise Expense Totals")
        plt.xlabel("Expense Category")
        plt.ylabel("Total Amount")
        plt.xticks(rotation=25, ha="right")
        plt.grid(axis="y", linestyle="--", alpha=0.35)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, height,
                     f"{height:.2f}", ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        plt.savefig(CHART_FILE, dpi=150)
        plt.close()

    print(f"Original records: {len(original)}")
    print(f"Cleaned records: {len(cleaned)}")
    print("\nCategory-wise totals:")
    print(totals.to_string(index=False))
    print(f"\nCreated: {CLEAN_FILE.name}, {TOTALS_FILE.name}, {CHART_FILE.name}")

if __name__ == "__main__":
    run_analysis()
