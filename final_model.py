import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

data = pd.read_csv("data/ml_dataset.csv")

print("Dataset shape:", data.shape)

# --------------------------------------------------
# SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = data.drop(
    columns=["patientunitstayid", "target"]
)

y = data["target"]

print("Number of features:", X.shape[1])

# --------------------------------------------------
# TRAIN FINAL RANDOM FOREST MODEL
# --------------------------------------------------

print("Training final Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)

model.fit(X, y)

print("Final model training completed.")

# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

joblib.dump(
    model,
    "final_model.pkl"
)

print(
    "Final model saved successfully: final_model.pkl"
)

# --------------------------------------------------
# SAVE FEATURE INFORMATION
# --------------------------------------------------

feature_info = {
    "feature_columns": list(X.columns),
    "threshold": 0.40
}

joblib.dump(
    feature_info,
    "feature_info.pkl"
)

print(
    "Feature information saved successfully: feature_info.pkl"
)

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(
    importance_df.head(10).to_string(
        index=False
    )
)

# --------------------------------------------------
# SAVE FEATURE IMPORTANCE
# --------------------------------------------------

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

print(
    "\nFeature importance saved successfully: "
    "feature_importance.csv"
)

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

print("\nModel: Random Forest")
print("Number of trees: 200")
print("Class balancing: enabled")
print("Prediction threshold: 0.40")
print("Target mapping: 0 = Alive, 1 = Expired")