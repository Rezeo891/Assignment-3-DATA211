# q3_split.py
# Assignment 3 - Question 3
# Loads kidney disease dataset, creates X and y, and performs a 70/30 train-test split

import pandas as pd
from sklearn.model_selection import train_test_split

POSSIBLE_FILES = ["kidney_disease.csv", "kidney disease.csv", "kidney_disease_data.csv"]

def load_kidney_data():
    for f in POSSIBLE_FILES:
        try:
            return pd.read_csv(f)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "Could not find kidney dataset. Put kidney_disease.csv in the same folder as this script."
    )

def main():
    df = load_kidney_data()

    # Allow either 'classification' or 'Classification'
    label_col = None
    for candidate in ["classification", "Classification"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise KeyError(f"Could not find label column. Available columns: {list(df.columns)}")

    # Convert feature columns to numeric (coerce errors to NaN), then drop rows with missing data
    X = df.drop(columns=[label_col]).apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[label_col], errors="coerce")

    data = pd.concat([X, y.rename("label")], axis=1).dropna()
    X_clean = data.drop(columns=["label"])
    y_clean = data["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=0.30, random_state=42
    )

    print("Question 3 Results")
    print("X shape (full after cleaning):", X_clean.shape)
    print("y length (full after cleaning):", len(y_clean))
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train length:", len(y_train))
    print("y_test length:", len(y_test))

    # Q3 Comments:
    # We should not train and test a model on the same data because the model can “memorize” the training examples,
    # which makes it look like it performs well even if it would fail on new, unseen data.
    # The testing set is used to evaluate how well the trained model generalizes to new data and gives a more realistic estimate
    # of performance in real-world use.

if __name__ == "__main__":
    main()
