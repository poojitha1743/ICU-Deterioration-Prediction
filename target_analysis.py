# ============================================================
# Early Patient Deterioration Prediction in ICU
# Target / Outcome Investigation
# ============================================================

import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. Dataset path
# ------------------------------------------------------------

CSV_FILE_PATH = "data/patient.csv"


# ------------------------------------------------------------
# 2. Load patient dataset
# ------------------------------------------------------------

def load_patient_data(filepath):

    print("=" * 70)
    print("LOADING ICU PATIENT DATASET")
    print("=" * 70)

    try:
        df = pd.read_csv(filepath)

        print("\nDataset loaded successfully.")

        return df

    except FileNotFoundError:
        print("\nERROR: patient.csv was not found.")
        print(f"Expected location: {filepath}")
        return None

    except Exception as error:
        print("\nERROR while loading the dataset:")
        print(error)
        return None


# ------------------------------------------------------------
# 3. Display basic dataset information
# ------------------------------------------------------------

def display_basic_information(df):

    print("\n" + "=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)

    print(f"\nNumber of rows    : {len(df)}")
    print(f"Number of columns : {len(df.columns)}")

    print("\nColumn Names")
    print("-" * 70)

    for column in df.columns:
        print(column)

    print("\nData Types")
    print("-" * 70)

    print(df.dtypes)

    print("\nFirst 5 Rows")
    print("-" * 70)

    print(df.head())


# ------------------------------------------------------------
# 4. Inspect important patient/outcome columns
# ------------------------------------------------------------

def inspect_important_columns(df):

    print("\n" + "=" * 70)
    print("IMPORTANT OUTCOME / TIMING COLUMNS")
    print("=" * 70)

    important_columns = [
        "patientunitstayid",
        "hospitaladmitoffset",
        "hospitaldischargeoffset",
        "unitadmitoffset",
        "unitdischargeoffset",
        "hospitaldischargestatus",
        "hospitaldischargeyear",
        "unitdischargestatus"
    ]

    existing_columns = [
        column
        for column in important_columns
        if column in df.columns
    ]

    if len(existing_columns) == 0:

        print("\nNone of the requested columns were found.")

        return

    print("\nColumns found:")

    for column in existing_columns:
        print(f"  - {column}")


    # --------------------------------------------------------
    # Display details for each important column
    # --------------------------------------------------------

    for column in existing_columns:

        print("\n" + "-" * 70)
        print(f"Column: {column}")
        print("-" * 70)

        print(f"Data type       : {df[column].dtype}")
        print(f"Unique values   : {df[column].nunique(dropna=True)}")
        print(f"Missing values  : {df[column].isna().sum()}")

        print("\nMost common values:")

        print(
            df[column]
            .value_counts(dropna=False)
            .head(10)
        )


# ------------------------------------------------------------
# 5. Search for possible outcome-related columns
# ------------------------------------------------------------

def find_outcome_columns(df):

    print("\n" + "=" * 70)
    print("POSSIBLE OUTCOME / DETERIORATION-RELATED COLUMNS")
    print("=" * 70)

    keywords = [
        "outcome",
        "death",
        "mortality",
        "discharge",
        "status",
        "expire",
        "mort"
    ]

    possible_columns = []

    for column in df.columns:

        column_lower = column.lower()

        for keyword in keywords:

            if keyword in column_lower:

                if column not in possible_columns:
                    possible_columns.append(column)

                break


    if len(possible_columns) == 0:

        print("\nNo obvious outcome-related columns were detected.")

        return []


    print("\nPotentially relevant columns:")

    for column in possible_columns:
        print(f"  - {column}")


    # --------------------------------------------------------
    # Inspect each possible outcome column
    # --------------------------------------------------------

    for column in possible_columns:

        print("\n" + "-" * 70)
        print(f"Possible Outcome Column: {column}")
        print("-" * 70)

        print(f"Data type     : {df[column].dtype}")
        print(
            f"Unique values : "
            f"{df[column].nunique(dropna=True)}"
        )

        print("\nMost common values:")

        print(
            df[column]
            .value_counts(dropna=False)
            .head(10)
        )


    return possible_columns


# ------------------------------------------------------------
# 6. Check whether patient outcome happens after admission
# ------------------------------------------------------------

def check_timing_information(df):

    print("\n" + "=" * 70)
    print("TIMING INFORMATION")
    print("=" * 70)

    timing_columns = [
        "hospitaladmitoffset",
        "hospitaldischargeoffset",
        "unitadmitoffset",
        "unitdischargeoffset"
    ]

    existing_timing_columns = [
        column
        for column in timing_columns
        if column in df.columns
    ]

    if len(existing_timing_columns) == 0:

        print("\nNo timing columns were found.")

        return


    for column in existing_timing_columns:

        print(f"\n{column}")

        print(
            f"Minimum : "
            f"{df[column].min()}"
        )

        print(
            f"Maximum : "
            f"{df[column].max()}"
        )

        print(
            f"Missing : "
            f"{df[column].isna().sum()}"
        )


# ------------------------------------------------------------
# 7. Explain target suitability
# ------------------------------------------------------------

def analyze_target_suitability(df, possible_columns):

    print("\n" + "=" * 70)
    print("TARGET VARIABLE INVESTIGATION")
    print("=" * 70)

    print(
        "\nThe purpose of this stage is to determine whether "
        "the dataset contains a real patient outcome that can "
        "be used as a machine-learning target."
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "We will NOT create an artificial deterioration label "
        "from vital-sign thresholds."
    )

    print(
        "\nWe will also avoid using information that would only "
        "become available after the prediction time."
    )


    if len(possible_columns) == 0:

        print(
            "\nNo obvious outcome column was detected automatically."
        )

        print(
            "\nFurther investigation of other eICU tables "
            "will be required before model training."
        )

        return


    print("\nPotential outcome columns requiring manual inspection:")

    for column in possible_columns:

        print(f"\n- {column}")

        print(
            "  The actual values above must be examined before "
            "deciding whether this can be used as an ML target."
        )


# ------------------------------------------------------------
# 8. Main program
# ------------------------------------------------------------

if __name__ == "__main__":

    # Load patient.csv
    patient_df = load_patient_data(CSV_FILE_PATH)

    # Stop if the dataset could not be loaded
    if patient_df is None:
        raise SystemExit


    # Display basic information
    display_basic_information(patient_df)


    # Inspect requested important columns
    inspect_important_columns(patient_df)


    # Search for possible outcome-related columns
    possible_outcome_columns = find_outcome_columns(
        patient_df
    )


    # Inspect timing information
    check_timing_information(patient_df)


    # Analyze possible target suitability
    analyze_target_suitability(
        patient_df,
        possible_outcome_columns
    )


    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TARGET INVESTIGATION COMPLETED")
    print("=" * 70)

    print(
        "\nNo machine-learning model was trained."
    )

    print(
        "No artificial target was created."
    )

    print(
        "No prediction endpoint was created."
    )

    print(
        "\nThe output above should be reviewed before "
        "selecting the final ML target."
    )

    print("=" * 70)