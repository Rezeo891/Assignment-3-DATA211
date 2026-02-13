# q4_knn.py
# Assignment 3 - Question 4
# Trains a KNN classifier (k=5), predicts test set, prints confusion matrix and metrics

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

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

    # KNN works better when features are scaled
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # In this assignment: 0 = CKD (Positive class), 1 = notckd (Negative class)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=0, zero_division=0)

    print("Question 4 Results (KNN, k=5)")
    print("Confusion Matrix (labels [0=CKD, 1=notckd]):")
    print(cm)
    print(f"Accuracy:  {acc}")
    print(f"Precision: {prec}")
    print(f"Recall:    {rec}")
    print(f"F1-score:  {f1}")

    # Q4 Comments:
    # In this problem, the positive class is CKD (label 0), meaning “has kidney disease.”
    # True Positive (TP) means the model predicted CKD and the person actually has CKD.
    # True Negative (TN) means the model predicted notckd and the person actually does not have CKD.
    # False Positive (FP) means the model predicted CKD but the person actually does not have CKD (a false alarm).
    # False Negative (FN) means the model predicted notckd but the person actually has CKD (a missed disease case).
    # Accuracy alone may not be enough because a model can have high accuracy but still miss many CKD patients if the classes are imbalanced.
    # If missing a kidney disease case is very serious, recall (sensitivity) is most important because it measures how many real CKD cases are found.

if __name__ == "__main__":
    main()
