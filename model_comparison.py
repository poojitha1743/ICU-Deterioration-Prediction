import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/ml_dataset.csv"

RANDOM_STATE = 42

TEST_SIZE = 0.20

RANDOM_FOREST_TREES = 200

PREDICTION_THRESHOLD = 0.40


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH
)

print(
    f"Dataset shape: {df.shape}"
)


# ============================================================
# PREPARE FEATURES AND TARGET
# ============================================================

# ID column is not used for machine learning
ID_COLUMN = "patientunitstayid"

# Target column
TARGET_COLUMN = "target"


# Make sure target exists
if TARGET_COLUMN not in df.columns:

    raise ValueError(
        f"Target column '{TARGET_COLUMN}' "
        "was not found in the dataset."
    )


# Select ML features
feature_columns = [
    column
    for column in df.columns
    if column not in [
        ID_COLUMN,
        TARGET_COLUMN
    ]
]


X = df[
    feature_columns
]

y = df[
    TARGET_COLUMN
]


print(
    f"Number of features: {len(feature_columns)}"
)

print(
    f"Number of samples: {len(df)}"
)


# ============================================================
# TARGET DISTRIBUTION
# ============================================================

print("\nTarget distribution:")

print(
    y.value_counts().sort_index()
)

print(
    "\nTarget mapping:"
)

print(
    "0 = Alive"
)

print(
    "1 = Expired"
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\nCreating stratified 80/20 train-test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples : {len(X_test)}"
)


# ============================================================
# MODEL 1 — LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("MODEL 1: LOGISTIC REGRESSION")
print("=" * 60)


logistic_model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ]
)


print(
    "\nTraining Logistic Regression..."
)

logistic_model.fit(
    X_train,
    y_train
)

print(
    "Logistic Regression training completed."
)


# Probability prediction
logistic_probability = (
    logistic_model.predict_proba(
        X_test
    )[:, 1]
)


# Apply the same 0.40 threshold
logistic_prediction = (
    logistic_probability >= PREDICTION_THRESHOLD
).astype(int)


# ============================================================
# LOGISTIC REGRESSION METRICS
# ============================================================

logistic_accuracy = accuracy_score(
    y_test,
    logistic_prediction
)

logistic_precision = precision_score(
    y_test,
    logistic_prediction,
    zero_division=0
)

logistic_recall = recall_score(
    y_test,
    logistic_prediction,
    zero_division=0
)

logistic_f1 = f1_score(
    y_test,
    logistic_prediction,
    zero_division=0
)

logistic_roc_auc = roc_auc_score(
    y_test,
    logistic_probability
)

logistic_cm = confusion_matrix(
    y_test,
    logistic_prediction
)


# ============================================================
# DISPLAY LOGISTIC REGRESSION RESULTS
# ============================================================

print("\nLogistic Regression Results")

print(
    f"Accuracy : {logistic_accuracy:.4f}"
)

print(
    f"Precision: {logistic_precision:.4f}"
)

print(
    f"Recall   : {logistic_recall:.4f}"
)

print(
    f"F1 Score : {logistic_f1:.4f}"
)

print(
    f"ROC-AUC  : {logistic_roc_auc:.4f}"
)

print(
    "\nConfusion Matrix:"
)

print(
    logistic_cm
)


# ============================================================
# MODEL 2 — RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("MODEL 2: RANDOM FOREST")
print("=" * 60)


random_forest_model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=RANDOM_FOREST_TREES,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ]
)


print(
    "\nTraining Random Forest..."
)

random_forest_model.fit(
    X_train,
    y_train
)

print(
    "Random Forest training completed."
)


# Probability prediction
random_forest_probability = (
    random_forest_model.predict_proba(
        X_test
    )[:, 1]
)


# Apply same threshold
random_forest_prediction = (
    random_forest_probability >= PREDICTION_THRESHOLD
).astype(int)


# ============================================================
# RANDOM FOREST METRICS
# ============================================================

random_forest_accuracy = accuracy_score(
    y_test,
    random_forest_prediction
)

random_forest_precision = precision_score(
    y_test,
    random_forest_prediction,
    zero_division=0
)

random_forest_recall = recall_score(
    y_test,
    random_forest_prediction,
    zero_division=0
)

random_forest_f1 = f1_score(
    y_test,
    random_forest_prediction,
    zero_division=0
)

random_forest_roc_auc = roc_auc_score(
    y_test,
    random_forest_probability
)

random_forest_cm = confusion_matrix(
    y_test,
    random_forest_prediction
)


# ============================================================
# DISPLAY RANDOM FOREST RESULTS
# ============================================================

print("\nRandom Forest Results")

print(
    f"Accuracy : {random_forest_accuracy:.4f}"
)

print(
    f"Precision: {random_forest_precision:.4f}"
)

print(
    f"Recall   : {random_forest_recall:.4f}"
)

print(
    f"F1 Score : {random_forest_f1:.4f}"
)

print(
    f"ROC-AUC  : {random_forest_roc_auc:.4f}"
)

print(
    "\nConfusion Matrix:"
)

print(
    random_forest_cm
)


# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

comparison_df = pd.DataFrame(
    {
        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],

        "Accuracy": [
            logistic_accuracy,
            random_forest_accuracy
        ],

        "Precision": [
            logistic_precision,
            random_forest_precision
        ],

        "Recall": [
            logistic_recall,
            random_forest_recall
        ],

        "F1 Score": [
            logistic_f1,
            random_forest_f1
        ],

        "ROC-AUC": [
            logistic_roc_auc,
            random_forest_roc_auc
        ]
    }
)


# ============================================================
# DISPLAY COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print()

print(
    comparison_df.to_string(
        index=False
    )
)


# ============================================================
# DETERMINE BEST MODEL
# ============================================================

best_model_row = comparison_df.loc[
    comparison_df["F1 Score"].idxmax()
]

best_model = best_model_row[
    "Model"
]


print(
    f"\nBest model based on F1 Score: "
    f"{best_model}"
)


# ============================================================
# SAVE COMPARISON RESULTS
# ============================================================

comparison_df.to_csv(
    "model_comparison.csv",
    index=False
)


print(
    "\nComparison table saved successfully:"
)

print(
    "model_comparison.csv"
)


# ============================================================
# SAVE COMPLETE COMPARISON INFORMATION
# ============================================================

comparison_info = {

    "comparison_table":
        comparison_df.to_dict(
            orient="records"
        ),

    "feature_columns":
        feature_columns,

    "test_size":
        TEST_SIZE,

    "random_state":
        RANDOM_STATE,

    "threshold":
        PREDICTION_THRESHOLD,

    "logistic_confusion_matrix":
        logistic_cm.tolist(),

    "random_forest_confusion_matrix":
        random_forest_cm.tolist(),

    "best_model":
        best_model
}


joblib.dump(
    comparison_info,
    "model_comparison.pkl"
)


print(
    "Complete comparison information saved:"
)

print(
    "model_comparison.pkl"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON COMPLETED")
print("=" * 60)

print(
    f"""
Both models were trained using:

Train/Test Split : 80% / 20%
Random State      : {RANDOM_STATE}
Features          : {len(feature_columns)}
Threshold         : {PREDICTION_THRESHOLD}
Class Balancing   : Enabled

Model 1:
Logistic Regression

Model 2:
Random Forest

Selected Model:
{best_model}
"""
)

print("=" * 60)