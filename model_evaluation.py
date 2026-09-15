import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)


# ============================================================
# LOAD DATASET
# ============================================================

data = pd.read_csv(
    "data/ml_dataset.csv"
)

print("Dataset shape:", data.shape)


# ============================================================
# SEPARATE FEATURES AND TARGET
# ============================================================

X = data.drop(
    columns=[
        "patientunitstayid",
        "target"
    ]
)

y = data["target"]


print(
    "Number of features:",
    X.shape[1]
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print(
    "\nTraining Random Forest for evaluation..."
)


model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)


model.fit(
    X_train,
    y_train
)


print(
    "Model training completed."
)


# ============================================================
# PREDICTIONS
# ============================================================

y_probability = model.predict_proba(
    X_test
)[:, 1]


# Use the same threshold selected earlier

threshold = 0.40


y_pred = (
    y_probability >= threshold
).astype(int)


# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    "\n=========================================="
)

print(
    "RANDOM FOREST MODEL EVALUATION"
)

print(
    "=========================================="
)

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

print(
    f"ROC-AUC  : {roc_auc:.4f}"
)

print(
    f"Threshold: {threshold:.2f}"
)


print(
    "\nConfusion Matrix:"
)

print(cm)


# ============================================================
# SAVE EVALUATION INFORMATION
# ============================================================

evaluation_info = {

    "accuracy": accuracy,

    "precision": precision,

    "recall": recall,

    "f1_score": f1,

    "roc_auc": roc_auc,

    "threshold": threshold,

    "confusion_matrix": cm.tolist(),

    "fpr": fpr.tolist(),

    "tpr": tpr.tolist(),

    "test_samples": len(X_test),

    "positive_test_samples": int(
        y_test.sum()
    ),

    "negative_test_samples": int(
        (y_test == 0).sum()
    )
}


joblib.dump(
    evaluation_info,
    "evaluation_info.pkl"
)


print(
    "\nEvaluation information saved successfully:"
)

print(
    "evaluation_info.pkl"
)