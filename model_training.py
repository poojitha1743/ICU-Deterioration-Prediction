import pandas as pd
import numpy as np

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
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
# Model Training and Evaluation Function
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
    # patientunitstayid is only an identifier.
    # It must NOT be used as an ML feature.
    id_column = "patientunitstayid"
    target_column = "target"

    # All columns except ID and target are input features
    feature_columns = [
        column
        for column in df.columns
        if column not in [id_column, target_column]
    ]

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    print("Number of input features:", len(feature_columns))

    # ---------------------------------------------------------
    # 3. Split into training and testing data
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
    # 4. Display target distribution
    # ---------------------------------------------------------
    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    # ---------------------------------------------------------
    # 5. Create imputer
    #
    # Missing vital-sign values are replaced using
    # the median value calculated from the training data.
    # ---------------------------------------------------------
    imputer = SimpleImputer(strategy="median")

    # ---------------------------------------------------------
    # 6. Define machine-learning models
    # ---------------------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        )
    }

    # ---------------------------------------------------------
    # 7. Try importing XGBoost
    # ---------------------------------------------------------
    try:
        from xgboost import XGBClassifier

        # Count the two classes
        negative_count = int((y_train == 0).sum())
        positive_count = int((y_train == 1).sum())

        # Ratio used to give more importance to the minority class
        if positive_count > 0:
            scale_pos_weight = negative_count / positive_count
        else:
            scale_pos_weight = 1.0

        models["XGBoost"] = XGBClassifier(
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

        print("\nXGBoost is available and will be trained.")

    except ImportError:
        print(
            "\nXGBoost is not installed. "
            "XGBoost will be skipped."
        )

    # ---------------------------------------------------------
    # 8. Train and evaluate every model
    # ---------------------------------------------------------
    results = []

    for model_name, model in models.items():

        print("\n" + "=" * 60)
        print("MODEL:", model_name)
        print("=" * 60)

        # Create a pipeline:
        # Step 1 -> fill missing values
        # Step 2 -> train the model
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model)
        ])

        # Train the model
        pipeline.fit(X_train, y_train)

        # Make predictions
        y_pred = pipeline.predict(X_test)

        # Probability of positive class
        y_probability = pipeline.predict_proba(X_test)[:, 1]

        # -----------------------------------------------------
        # Evaluation metrics
        # -----------------------------------------------------
        accuracy = accuracy_score(y_test, y_pred)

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

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        # -----------------------------------------------------
        # Print evaluation results
        # -----------------------------------------------------
        print("\nAccuracy:", round(accuracy, 4))
        print("Precision (Expired = 1):", round(precision, 4))
        print("Recall (Expired = 1):", round(recall, 4))
        print("F1-score (Expired = 1):", round(f1, 4))
        print("ROC-AUC:", round(roc_auc, 4))

        print("\nConfusion Matrix:")
        print(cm)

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

    # ---------------------------------------------------------
    # 9. Create model comparison DataFrame
    # ---------------------------------------------------------
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ---------------------------------------------------------
    # 10. Identify the best model
    #
    # F1-score for the positive class is the primary criterion.
    # ---------------------------------------------------------
    best_model_row = results_df.loc[
        results_df["F1"].idxmax()
    ]

    print("\n" + "=" * 60)
    print("BEST MODEL")
    print("=" * 60)

    print(
        "Best model based on positive-class F1-score:",
        best_model_row["Model"]
    )

    print(
        "F1-score:",
        round(best_model_row["F1"], 4)
    )

    print(
        "Precision:",
        round(best_model_row["Precision"], 4)
    )

    print(
        "Recall:",
        round(best_model_row["Recall"], 4)
    )

    print(
        "ROC-AUC:",
        round(best_model_row["ROC_AUC"], 4)
    )

    # Return comparison results
    return results_df


# ---------------------------------------------------------
# Main block
# ---------------------------------------------------------
if __name__ == "__main__":

    train_and_evaluate_models()