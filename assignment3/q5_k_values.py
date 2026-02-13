# q5_k_values.py
# Assignment 3 - Question 5
# Trains KNN models with k = 1,3,5,7,9 and compares test accuracy

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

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

    label_col = None
    for candidate in ["classification", "Classification"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise KeyError(f"Could not find label column. Available columns: {list(df.columns)}")

    X = df.drop(columns=[label_col]).apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[label_col], errors="coerce")

    data = pd.concat([X, y.rename("label")], axis=1).dropna()
    X_clean = data.drop(columns=["label"])
    y_clean = data["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=0.30, random_state=42
    )

    k_values = [1, 3, 5, 7, 9]
    results = []

    for k in k_values:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k))
        ])
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append({"k": k, "accuracy": acc})

    table = pd.DataFrame(results)
    print("Question 5 Results (Test Accuracy by k)")
    print(table.to_string(index=False))

    best_row = table.loc[table["accuracy"].idxmax()]
    print(f"\nBest k by test accuracy: k={int(best_row['k'])} (accuracy={best_row['accuracy']})")

    # Q5 Comments:
    # Increasing k makes the model consider more neighbors, which usually smooths the decision boundary and reduces sensitivity to noise.
    # Very small k (like k=1) can overfit because the prediction depends heavily on a single nearest point, including outliers.
    # Very large k can underfit because it averages over too many neighbors and may ignore important local patterns in the data.

if __name__ == "__main__":
    main()
