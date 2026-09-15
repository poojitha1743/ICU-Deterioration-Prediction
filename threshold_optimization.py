import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def optimize_prediction_threshold():

    dataset_path = "data/ml_dataset.csv"

    print("Loading ML dataset...")

    df = pd.read_csv(dataset_path)

    print("\nDataset shape:", df.shape)

    id_column = "patientunitstayid"
    target_column = "target"

    feature_columns = [
        column
        for column in df.columns
        if column not in [id_column, target_column]
    ]

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    print("Number of input features:", len(feature_columns))

    # --------------------------------------------------
    # Train-test split
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)

    # --------------------------------------------------
    # Random Forest pipeline
    # --------------------------------------------------

    random_forest_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    print("\nTraining Random Forest...")

    random_forest_pipeline.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    # --------------------------------------------------
    # Get probability of Expired class
    # --------------------------------------------------

    y_probability = random_forest_pipeline.predict_proba(
        X_test
    )[:, 1]

    # --------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    print("\nROC-AUC:", round(roc_auc, 4))

    # --------------------------------------------------
    # Test different thresholds
    # --------------------------------------------------

    thresholds = [
        0.50,
        0.40,
        0.30,
        0.20,
        0.10
    ]

    results = []

    print("\n" + "=" * 70)
    print("THRESHOLD COMPARISON")
    print("=" * 70)

    for threshold in thresholds:

        # Convert probabilities into predictions
        y_pred = (
            y_probability >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        precision = precision_score(
            y_test,
            y_pred,
            pos_label=1,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            pos_label=1,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            pos_label=1,
            zero_division=0
        )

        confusion = confusion_matrix(
            y_test,
            y_pred
        )

        print("\nThreshold:", threshold)

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))

        print("Confusion Matrix:")
        print(confusion)

        results.append({
            "Threshold": threshold,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc
        })

    # --------------------------------------------------
    # Results table
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("FINAL THRESHOLD COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # --------------------------------------------------
    # Best threshold based on F1
    # --------------------------------------------------

    best_f1_row = results_df.loc[
        results_df["F1"].idxmax()
    ]

    print("\n" + "=" * 70)
    print("BEST THRESHOLD BASED ON F1-SCORE")
    print("=" * 70)

    print(
        "Best threshold:",
        best_f1_row["Threshold"]
    )

    print(
        "F1-score:",
        round(best_f1_row["F1"], 4)
    )

    print(
        "Precision:",
        round(best_f1_row["Precision"], 4)
    )

    print(
        "Recall:",
        round(best_f1_row["Recall"], 4)
    )

    print(
        "ROC-AUC:",
        round(best_f1_row["ROC_AUC"], 4)
    )

    # --------------------------------------------------
    # Best threshold based on Recall
    # --------------------------------------------------

    best_recall_row = results_df.loc[
        results_df["Recall"].idxmax()
    ]

    print("\n" + "=" * 70)
    print("BEST THRESHOLD BASED ON RECALL")
    print("=" * 70)

    print(
        "Best threshold:",
        best_recall_row["Threshold"]
    )

    print(
        "Recall:",
        round(best_recall_row["Recall"], 4)
    )

    print(
        "Precision:",
        round(best_recall_row["Precision"], 4)
    )

    print(
        "F1-score:",
        round(best_recall_row["F1"], 4)
    )

    return results_df


if __name__ == "__main__":

    optimize_prediction_threshold()