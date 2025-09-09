"""
churn_model.py

Customer Churn Prediction (SVM, MLP, Naive Bayes, Decision Tree)
- Loads dataset from dataset/churn_cleaned_new.csv (auto-detected relative to this file).
- Preprocesses data: drops ID, encodes target, one-hot encodes categoricals, scales, PCA.
- Trains 4 classifiers and evaluates accuracy/precision/recall/f1 across multiple runs.

Make sure you have these packages installed:
    pip install pandas numpy scikit-learn
"""

import os
import sys
import random
import numpy as np
import pandas as pd

from collections import defaultdict
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

# -------------------------
# Config
# -------------------------
NUM_RUN = 5               # Number of repeated experiments (for averaging)
NUM_TEST_RECORDS = 100    # Number of test records per class (approx) for each run
PCA_COMPONENTS = 15       # desired components after PCA (will be clipped if features < this)
RANDOM_STATE = 42         # reproducibility for splits and classifiers

# -------------------------
# Utility functions
# -------------------------
def locate_dataset(filename="churn_cleaned_new.csv"):
    base_path = os.path.dirname(__file__)
    dataset_path = os.path.join(base_path, "dataset", filename)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}\n"
                                "Put the dataset file in the 'dataset' folder next to this script.")
    return dataset_path

def load_and_preprocess(csv_path):
    """
    Loads dataset with pandas and pre-processes it:
    - Detect target column 'Churn' (case-insensitive) or use last column
    - Convert target (Yes/No) to 1/0 if needed
    - Drop typical ID columns like 'customerID' if present
    - One-hot encode categorical columns (pd.get_dummies)
    - Return features (numpy array) and labels (numpy array)
    """
    df = pd.read_csv(csv_path)

    # If DataFrame has no rows -> error
    if df.shape[0] == 0:
        raise ValueError("Dataset is empty.")

    # Find target column
    possible_targets = [c for c in df.columns if c.lower() == "churn"]
    if possible_targets:
        target_col = possible_targets[0]
    else:
        # fallback: use last column
        target_col = df.columns[-1]
        print(f"[WARN] 'Churn' column not found; using last column '{target_col}' as target.")

    # Drop obvious ID column if present
    id_candidates = [c for c in df.columns if c.lower() in ("customerid", "id", "custid")]
    if id_candidates:
        for c in id_candidates:
            print(f"[INFO] Dropping ID column: {c}")
            df = df.drop(columns=[c])

    # Convert target to numeric (1 = churn, 0 = no churn)
    if df[target_col].dtype == object or df[target_col].dtype.name == 'category':
        df[target_col] = df[target_col].str.strip()
        # Common values: 'Yes'/'No', 'Y'/'N', '1'/'0'
        df[target_col] = df[target_col].replace({'Yes': 1, 'No': 0, 'Y': 1, 'N': 0})
        try:
            df[target_col] = pd.to_numeric(df[target_col])
        except Exception:
            # If still non-numeric, map unique values to 0/1
            uniques = df[target_col].unique().tolist()
            if len(uniques) != 2:
                raise ValueError(f"Target column '{target_col}' has more than 2 classes: {uniques}")
            mapping = {uniques[0]: 0, uniques[1]: 1}
            df[target_col] = df[target_col].map(mapping)

    # Ensure binary 0/1
    if not set(df[target_col].unique()).issubset({0, 1}):
        raise ValueError(f"Target column '{target_col}' must be binary 0/1 after conversion. Found values: {df[target_col].unique()}")

    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    # One-hot encode categoricals
    X = pd.get_dummies(X, drop_first=True)

    # Convert to numpy arrays
    X_arr = X.values.astype(float)
    y_arr = y.values.astype(int)

    return X_arr, y_arr, X.shape[1]

# -------------------------
# Model training & evaluation
# -------------------------
def build_classifiers():
    svm_model = SVC(kernel='rbf', C=10, gamma=0.01, probability=False, random_state=RANDOM_STATE)
    mlp_model = MLPClassifier(activation='logistic',
                              solver='lbfgs',
                              alpha=0.1,
                              momentum=0.1,
                              hidden_layer_sizes=(350, 350, 250),
                              max_iter=1000,
                              random_state=RANDOM_STATE)
    nb_model = GaussianNB()
    dt_model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    return {"SVM": svm_model, "MLP": mlp_model, "NB": nb_model, "DT": dt_model}

def evaluate_once(X, y, num_test_per_class=NUM_TEST_RECORDS):
    """
    Performs one run:
    - stratified split to get approx num_test_per_class per label
    - scaling, PCA, training models, and evaluation
    Returns per-model metrics.
    """
    n = X.shape[0]
    # compute test_size fraction so that approx 2*num_test_per_class total test size
    desired_test_total = 2 * num_test_per_class
    test_size = min(max(desired_test_total / n, 0.05), 0.4)  # keep between 5% and 40% as reasonable
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                        stratify=y, random_state=random.randint(0, 999999))

    # Standardize
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # PCA - choose components <= features
    n_features = X_train_s.shape[1]
    n_components = min(PCA_COMPONENTS, n_features)
    if n_components < 1:
        raise ValueError("Not enough features for PCA.")
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(X_train_s)
    X_train_p = pca.transform(X_train_s)
    X_test_p = pca.transform(X_test_s)

    models = build_classifiers()
    results = {}

    for name, model in models.items():
        # Fit
        try:
            model.fit(X_train_p, y_train)
        except Exception as exc:
            print(f"[ERROR] Training {name} failed: {exc}")
            raise

        y_pred = model.predict(X_test_p)

        acc = accuracy_score(y_test, y_pred)
        # For binary classification metrics
        pre, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)

        cm = confusion_matrix(y_test, y_pred)
        results[name] = {"accuracy": acc, "precision": pre, "recall": rec, "f1": f1, "cm": cm, "y_test": y_test, "y_pred": y_pred}

    return results

# -------------------------
# Main execution
# -------------------------
def main():
    try:
        csv_path = locate_dataset()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    print(f"[INFO] Loading and preprocessing dataset from: {csv_path}")
    X, y, n_features = load_and_preprocess(csv_path)
    print(f"[INFO] Data loaded. Samples: {X.shape[0]}, Features after encoding: {n_features}")

    # trackers
    tracker = defaultdict(list)

    for run in range(1, NUM_RUN + 1):
        print(f"\n================== Run {run} / {NUM_RUN} ==================\n")
        run_results = evaluate_once(X, y, num_test_per_class=NUM_TEST_RECORDS)
        for model_name, metrics in run_results.items():
            acc = metrics["accuracy"]
            pre = metrics["precision"]
            rec = metrics["recall"]
            f1 = metrics["f1"]
            tracker[model_name + "_acc"].append(acc)
            tracker[model_name + "_pre"].append(pre)
            tracker[model_name + "_rec"].append(rec)
            tracker[model_name + "_f1"].append(f1)

            print(f"{model_name} -> Accuracy: {acc*100:.2f}%  | Precision: {pre:.3f}  | Recall: {rec:.3f}  | F1: {f1:.3f}")

    # Final summary
    print("\n===========================================\n")
    for model in ["SVM", "MLP", "NB", "DT"]:
        accs = tracker[model + "_acc"]
        pres = tracker[model + "_pre"]
        recs = tracker[model + "_rec"]
        f1s = tracker[model + "_f1"]
        print(f"Model: {model}")
        print(f"  Accuracy (avg ± std): {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        print(f"  Precision(avg ± std): {np.mean(pres):.4f} ± {np.std(pres):.4f}")
        print(f"  Recall   (avg ± std): {np.mean(recs):.4f} ± {np.std(recs):.4f}")
        print(f"  F1 Score (avg ± std): {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
        print("--------------------------------------------------")

    print("\n[INFO] Done.\n")

if __name__ == "__main__":
    main()
