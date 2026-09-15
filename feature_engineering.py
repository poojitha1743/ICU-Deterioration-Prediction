import pandas as pd
import numpy as np


# ---------------------------------------------------------
# Feature Engineering Function
# ---------------------------------------------------------
def create_ml_dataset():

    # File paths
    vital_file = "data/vitalPeriodic.csv"
    patient_file = "data/patient.csv"

    # ---------------------------------------------------------
    # 1. Load the datasets
    # ---------------------------------------------------------
    print("Loading datasets...")

    vital_df = pd.read_csv(vital_file)
    patient_df = pd.read_csv(patient_file)

    print("Vital dataset loaded:", vital_df.shape)
    print("Patient dataset loaded:", patient_df.shape)

    # ---------------------------------------------------------
    # 2. Select required vital-sign columns
    # ---------------------------------------------------------
    required_vital_columns = [
        "patientunitstayid",
        "observationoffset",
        "heartrate",
        "sao2",
        "respiration",
        "systemicsystolic",
        "temperature"
    ]

    # Keep only columns that are available
    available_columns = [
        column for column in required_vital_columns
        if column in vital_df.columns
    ]

    vital_df = vital_df[available_columns].copy()

    # ---------------------------------------------------------
    # 3. Rename vital-sign columns
    # ---------------------------------------------------------
    column_mapping = {
        "heartrate": "heart_rate",
        "sao2": "spo2",
        "respiration": "respiratory_rate",
        "systemicsystolic": "blood_pressure",
        "temperature": "temperature"
    }

    vital_df = vital_df.rename(columns=column_mapping)

    # ---------------------------------------------------------
    # 4. Convert time and vital signs to numeric
    # ---------------------------------------------------------
    vital_df["observationoffset"] = pd.to_numeric(
        vital_df["observationoffset"],
        errors="coerce"
    )

    vital_columns = [
        "heart_rate",
        "spo2",
        "respiratory_rate",
        "blood_pressure",
        "temperature"
    ]

    for column in vital_columns:
        if column in vital_df.columns:
            vital_df[column] = pd.to_numeric(
                vital_df[column],
                errors="coerce"
            )

    # ---------------------------------------------------------
    # 5. Keep only first 6 hours of ICU observations
    #
    # observationoffset is in minutes.
    # 6 hours = 6 * 60 = 360 minutes.
    # ---------------------------------------------------------
    vital_df = vital_df[
        (vital_df["observationoffset"] >= 0) &
        (vital_df["observationoffset"] <= 360)
    ].copy()

    print(
        "\nVital observations in first 6 hours:",
        len(vital_df)
    )

    # ---------------------------------------------------------
    # 6. Sort observations by patient and time
    #
    # Sorting is important because we need the
    # last observed value for every vital sign.
    # ---------------------------------------------------------
    vital_df = vital_df.sort_values(
        by=["patientunitstayid", "observationoffset"]
    )

    # ---------------------------------------------------------
    # 7. Calculate features for every ICU stay
    # ---------------------------------------------------------
    feature_list = []

    for patient_id, group in vital_df.groupby("patientunitstayid"):

        patient_features = {
            "patientunitstayid": patient_id
        }

        # Calculate statistics for each vital sign
        for vital in vital_columns:

            if vital in group.columns:

                values = group[vital].dropna()

                # Mean
                if len(values) > 0:
                    patient_features[f"{vital}_mean"] = values.mean()
                else:
                    patient_features[f"{vital}_mean"] = np.nan

                # Minimum
                if len(values) > 0:
                    patient_features[f"{vital}_min"] = values.min()
                else:
                    patient_features[f"{vital}_min"] = np.nan

                # Maximum
                if len(values) > 0:
                    patient_features[f"{vital}_max"] = values.max()
                else:
                    patient_features[f"{vital}_max"] = np.nan

                # Standard deviation
                if len(values) > 0:
                    patient_features[f"{vital}_std"] = values.std()
                else:
                    patient_features[f"{vital}_std"] = np.nan

                # Last observed value
                if len(values) > 0:
                    patient_features[f"{vital}_last"] = values.iloc[-1]
                else:
                    patient_features[f"{vital}_last"] = np.nan

            else:
                # If the vital-sign column does not exist
                patient_features[f"{vital}_mean"] = np.nan
                patient_features[f"{vital}_min"] = np.nan
                patient_features[f"{vital}_max"] = np.nan
                patient_features[f"{vital}_std"] = np.nan
                patient_features[f"{vital}_last"] = np.nan

        feature_list.append(patient_features)

    # Convert feature list into DataFrame
    features_df = pd.DataFrame(feature_list)

    # ---------------------------------------------------------
    # 8. Prepare patient outcome data
    # ---------------------------------------------------------

    # Keep only the required columns
    outcome_df = patient_df[
        ["patientunitstayid", "hospitaldischargestatus"]
    ].copy()

    # Remove rows where outcome is missing
    outcome_df = outcome_df.dropna(
        subset=["hospitaldischargestatus"]
    )

    # ---------------------------------------------------------
    # 9. Convert target labels
    #
    # Alive   -> 0
    # Expired -> 1
    # ---------------------------------------------------------
    target_mapping = {
        "Alive": 0,
        "Expired": 1
    }

    outcome_df["target"] = outcome_df[
        "hospitaldischargestatus"
    ].map(target_mapping)

    # Remove any unexpected outcome values
    outcome_df = outcome_df.dropna(subset=["target"])

    # Convert target to integer
    outcome_df["target"] = outcome_df["target"].astype(int)

    # We no longer need the original text outcome column
    outcome_df = outcome_df[
        ["patientunitstayid", "target"]
    ]

    # ---------------------------------------------------------
    # 10. Remove duplicate patient IDs from outcome data
    # ---------------------------------------------------------
    outcome_df = outcome_df.drop_duplicates(
        subset=["patientunitstayid"]
    )

    # ---------------------------------------------------------
    # 11. Print number of ICU stays before merging
    # ---------------------------------------------------------
    print(
        "\nNumber of ICU stays before merging:",
        len(features_df)
    )

    # ---------------------------------------------------------
    # 12. Merge engineered features with target
    # ---------------------------------------------------------
    ml_dataset = pd.merge(
        features_df,
        outcome_df,
        on="patientunitstayid",
        how="inner"
    )

    # ---------------------------------------------------------
    # 13. Print number of ICU stays after merging
    # ---------------------------------------------------------
    print(
        "Number of ICU stays after merging:",
        len(ml_dataset)
    )

    # ---------------------------------------------------------
    # 14. Count positive and negative targets
    # ---------------------------------------------------------
    positive_targets = int(
        (ml_dataset["target"] == 1).sum()
    )

    negative_targets = int(
        (ml_dataset["target"] == 0).sum()
    )

    print(
        "Number of positive targets (Expired):",
        positive_targets
    )

    print(
        "Number of negative targets (Alive):",
        negative_targets
    )

    # ---------------------------------------------------------
    # 15. Arrange final column order
    # ---------------------------------------------------------
    feature_columns = [
        column
        for column in ml_dataset.columns
        if column not in ["patientunitstayid", "target"]
    ]

    ml_dataset = ml_dataset[
        ["patientunitstayid"] +
        feature_columns +
        ["target"]
    ]

    # ---------------------------------------------------------
    # 16. Print final dataset information
    # ---------------------------------------------------------
    print(
        "\nFinal dataset shape:",
        ml_dataset.shape
    )

    print("\nTarget distribution:")
    print(ml_dataset["target"].value_counts())

    print("\nFirst 5 rows:")
    print(ml_dataset.head())

    # ---------------------------------------------------------
    # 17. Save the final ML dataset
    # ---------------------------------------------------------
    output_file = "data/ml_dataset.csv"

    ml_dataset.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nML dataset saved successfully to: {output_file}"
    )

    # Return dataset
    return ml_dataset


# ---------------------------------------------------------
# Main block
# ---------------------------------------------------------
if __name__ == "__main__":

    create_ml_dataset()