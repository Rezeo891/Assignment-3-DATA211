# q1_stats.py
# Assignment 3 - Question 1
# Computes mean, median, std, min, max for ViolentCrimesPerPop

import pandas as pd

# Try common filenames (adjust if needed)
POSSIBLE_FILES = ["crime.csv", "crime1.csv", "Crime.csv", "CrimeData.csv"]

def load_crime_data():
    for f in POSSIBLE_FILES:
        try:
            return pd.read_csv(f)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "Could not find crime dataset. Put crime.csv (or crime1.csv) in the same folder as this script."
    )

def main():
    df = load_crime_data()

    col = "ViolentCrimesPerPop"
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found. Available columns: {list(df.columns)}")

    # Convert to numeric and drop missing values
    x = pd.to_numeric(df[col], errors="coerce").dropna()

    mean_val = x.mean()
    median_val = x.median()
    std_val = x.std()
    min_val = x.min()
    max_val = x.max()

    print("Question 1 Results (ViolentCrimesPerPop)")
    print(f"Mean: {mean_val}")
    print(f"Median: {median_val}")
    print(f"Standard deviation: {std_val}")
    print(f"Minimum: {min_val}")
    print(f"Maximum: {max_val}")

    # Q1 Comments:
    # If the mean is noticeably larger than the median, the distribution is likely right-skewed (a few large values pull the mean up).
    # If the mean is noticeably smaller than the median, the distribution is likely left-skewed (a few small values pull the mean down).
    # If the mean and median are close, the distribution may be roughly symmetric.
    #
    # Extreme values affect the mean more than the median because the mean uses every value directly in the average,
    # while the median depends only on the middle position after sorting, so outliers don't move it as much.

if __name__ == "__main__":
    main()
