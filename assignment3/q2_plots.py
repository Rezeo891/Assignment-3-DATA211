# q2_plots.py
# Assignment 3 - Question 2
# Creates histogram + boxplot for ViolentCrimesPerPop and saves them as PNG files

import pandas as pd
import matplotlib.pyplot as plt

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

    x = pd.to_numeric(df[col], errors="coerce").dropna()

    # Histogram
    plt.figure()
    plt.hist(x, bins=30)
    plt.title("Histogram of ViolentCrimesPerPop")
    plt.xlabel("ViolentCrimesPerPop")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("q2_histogram.png", dpi=200)
    plt.show()

    # Box plot
    plt.figure()
    plt.boxplot(x, vert=True)
    plt.title("Box Plot of ViolentCrimesPerPop")
    plt.xlabel("ViolentCrimesPerPop")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig("q2_boxplot.png", dpi=200)
    plt.show()

    # Q2 Comments:
    # The histogram shows how the ViolentCrimesPerPop values are distributed across the dataset and whether most values cluster in a certain range.
    # If the histogram has a long tail to the right, it suggests right-skewness where a small number of communities have much higher crime rates.
    # The box plot shows the median as the line inside the box, which represents the middle value of the data after sorting.
    # The size of the box (IQR) shows how spread out the middle 50% of values are.
    # Any points beyond the whiskers are potential outliers, meaning unusually high or low values compared to the rest of the data.
    # If many outliers appear, it suggests some communities differ strongly from typical values in the dataset.

if __name__ == "__main__":
    main()
