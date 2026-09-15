import pandas as pd
import numpy as np

# Scikit-learn imports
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


# ---------------------------------------------------------
# Improved Baseline Model Training and Evaluation
# ---------------------------------------------------------
def train_and_evaluate_models():

    # ---------------------------------------------------------
    # 1. Load the ML dataset
    # ---------------------------------------------------------
    dataset_path = "data/ml_dataset.csv"

    print("Loading ML dataset...")

    df = pd.read_csv(dataset_path)

    print("\nDataset shape:", df.shape)

    # ---------------------------------------------------------
    # 2. Separate ID, features, and target
    # ---------------------------------------------------------
    id_column = "patientunitstayid"
    target_column = "target"

    # Use all engineered vital-sign columns as features.
    # Do NOT use patientunitstayid as a feature.
    feature_columns = [
        column
        for column in df.columns
        if column not in [id_column, target_column]
    ]

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    print("Number of input features:", len(feature_columns))

    # ---------------------------------------------------------
    # 3. Split the dataset
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)

    # ---------------------------------------------------------
    # 4. Target distribution
    # ---------------------------------------------------------
    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    # ---------------------------------------------------------
    # 5. Define Logistic Regression pipeline
    #
    # Step 1:
    # Replace missing values with the median.
    #
    # Step 2:
    # Standardize features so they have similar scales.
    #
    # Step 3:
    # Train Logistic Regression with balanced class weights.
    # ---------------------------------------------------------
    logistic_regression_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )
        )
    ])

    # ---------------------------------------------------------
    # 6. Define Random Forest pipeline
    #
    # Random Forest does not require feature scaling,
    # but missing values still need to be handled.
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # 7. Store available models
    # ---------------------------------------------------------
    models = {
        "Logistic Regression": logistic_regression_pipeline,
        "Random Forest": random_forest_pipeline
    }

    # ---------------------------------------------------------
    # 8. Try to import XGBoost
    # ---------------------------------------------------------
    try:

        from xgboost import XGBClassifier

        # Count training samples in each class
        negative_count = int((y_train == 0).sum())
        positive_count = int((y_train == 1).sum())

        # Calculate class imbalance ratio
        if positive_count > 0:
            scale_pos_weight = (
                negative_count / positive_count
            )
        else:
            scale_pos_weight = 1.0

        print("\nXGBoost is installed.")
        print(
            "XGBoost scale_pos_weight:",
            round(scale_pos_weight, 4)
        )

        # XGBoost model
        xgb_model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42
        )

        # XGBoost also needs missing-value handling.
        xgb_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                xgb_model
            )
        ])

        models["XGBoost"] = xgb_pipeline

    except ImportError:

        print(
            "\nXGBoost is not installed. "
            "XGBoost will be skipped."
        )

    # ---------------------------------------------------------
    # 9. Previous baseline results
    # ---------------------------------------------------------
    previous_results = {
        "Logistic Regression": {
            "F1": 0.2275,
            "ROC_AUC": 0.6610
        },
        "Random Forest": {
            "F1": 0.2857,
            "ROC_AUC": 0.7289
        }
    }

    # ---------------------------------------------------------
    # 10. Train and evaluate each model
    # ---------------------------------------------------------
    results = []

    for model_name, model_pipeline in models.items():

        print("\n" + "=" * 60)
        print("MODEL:", model_name)
        print("=" * 60)

        # Train model
        print("\nTraining model...")

        model_pipeline.fit(X_train, y_train)

        print("Training completed.")

        # -----------------------------------------------------
        # Make predictions
        # -----------------------------------------------------
        y_pred = model_pipeline.predict(X_test)

        # Probability of Expired class
        y_probability = model_pipeline.predict_proba(X_test)[:, 1]

        # -----------------------------------------------------
        # Calculate evaluation metrics
        # -----------------------------------------------------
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

        roc_auc = roc_auc_score(
            y_test,
            y_probability
        )

        # Confusion matrix
        confusion = confusion_matrix(
            y_test,
            y_pred
        )

        # -----------------------------------------------------
        # Print results
        # -----------------------------------------------------
        print("\nEvaluation Results")

        print(
            "Accuracy:",
            round(accuracy, 4)
        )

        print(
            "Precision (Expired = 1):",
            round(precision, 4)
        )

        print(
            "Recall (Expired = 1):",
            round(recall, 4)
        )

        print(
            "F1-score (Expired = 1):",
            round(f1, 4)
        )

        print(
            "ROC-AUC:",
            round(roc_auc, 4)
        )

        print("\nConfusion Matrix:")
        print(confusion)

        # -----------------------------------------------------
        # Store results
        # -----------------------------------------------------
        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc
        })

        # -----------------------------------------------------
        # Compare with previous baseline
        # -----------------------------------------------------
        if model_name in previous_results:

            previous_f1 = previous_results[
                model_name
            ]["F1"]

            previous_roc_auc = previous_results[
                model_name
            ]["ROC_AUC"]

            print("\nComparison with Previous Baseline")

            # F1 comparison
            if f1 > previous_f1:
                print(
                    f"F1-score improved: "
                    f"{previous_f1:.4f} -> {f1:.4f}"
                )
            elif f1 < previous_f1:
                print(
                    f"F1-score decreased: "
                    f"{previous_f1:.4f} -> {f1:.4f}"
                )
            else:
                print(
                    f"F1-score unchanged: "
                    f"{f1:.4f}"
                )

            # ROC-AUC comparison
            if roc_auc > previous_roc_auc:
                print(
                    f"ROC-AUC improved: "
                    f"{previous_roc_auc:.4f} -> {roc_auc:.4f}"
                )
            elif roc_auc < previous_roc_auc:
                print(
                    f"ROC-AUC decreased: "
                    f"{previous_roc_auc:.4f} -> {roc_auc:.4f}"
                )
            else:
                print(
                    f"ROC-AUC unchanged: "
                    f"{roc_auc:.4f}"
                )

    # ---------------------------------------------------------
    # 11. Create comparison DataFrame
    # ---------------------------------------------------------
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # ---------------------------------------------------------
    # 12. Find best model based on F1-score
    # ---------------------------------------------------------
    best_f1_row = results_df.loc[
        results_df["F1"].idxmax()
    ]

    print("\n" + "=" * 60)
    print("BEST MODEL BASED ON F1-SCORE")
    print("=" * 60)

    print(
        "Best model:",
        best_f1_row["Model"]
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

    # ---------------------------------------------------------
    # 13. Find model with highest ROC-AUC
    # ---------------------------------------------------------
    best_auc_row = results_df.loc[
        results_df["ROC_AUC"].idxmax()
    ]

    print("\n" + "=" * 60)
    print("BEST MODEL BASED ON ROC-AUC")
    print("=" * 60)

    print(
        "Best model:",
        best_auc_row["Model"]
    )

    print(
        "ROC-AUC:",
        round(best_auc_row["ROC_AUC"], 4)
    )

    # Return comparison table
    return results_df


# ---------------------------------------------------------
# Main block
# ---------------------------------------------------------
if __name__ == "__main__":

    train_and_evaluate_models()