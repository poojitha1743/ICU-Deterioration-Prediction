import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px


def load_and_prepare_data(filepath):
    """
    Load and prepare ICU vital-sign time-series data from a CSV file
    (e.g. a table from the eICU Collaborative Research Database Demo).

    This function does NOT assume fixed column names. Instead, it inspects
    the actual columns present in the CSV and tries to match them to the
    ICU variables we care about (patient id, time, heart rate, SpO2,
    respiratory rate, blood pressure, temperature) using keyword matching.

    Parameters
    ----------
    filepath : str
        Path to the CSV file to load.

    Returns
    -------
    pandas.DataFrame
        The cleaned and standardized DataFrame, sorted by patient_id and
        time, with missing values reported but NOT removed.
    """

    # ------------------------------------------------------------------
    # 1. Load the CSV file
    # ------------------------------------------------------------------
    df = pd.read_csv(filepath)

    # ------------------------------------------------------------------
    # 2. Display basic information about the dataset
    # ------------------------------------------------------------------
    print("=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)
    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")
    print("\nColumn names:")
    print(list(df.columns))
    print("\nFirst 5 rows:")
    print(df.head())

    # ------------------------------------------------------------------
    # 3. Check missing values, duplicate rows, and data types
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("INITIAL DATA QUALITY CHECKS")
    print("=" * 70)

    print("\nMissing values per column (raw dataset):")
    print(df.isnull().sum())

    n_duplicates = df.duplicated().sum()
    print(f"\nNumber of duplicate rows (raw dataset): {n_duplicates}")

    print("\nData types of all columns:")
    print(df.dtypes)

    # ------------------------------------------------------------------
    # 4. Identify important ICU columns
    # ------------------------------------------------------------------

    column_keywords = {
        "patient_id": [
            "patientunitstayid",
            "patient_id",
            "patientid",
            "uniquepid"
        ],

        "time": [
            "observationoffset",
            "chartoffset",
            "offset",
            "observationtime",
            "chart_time",
            "time",
            "timestamp"
        ],

        "heart_rate": [
            "heartrate",
            "heart_rate",
            "pulse"
        ],

        "spo2": [
            "spo2",
            "sao2",
            "o2saturation",
            "oxygensaturation"
        ],

        "respiratory_rate": [
            "respiratoryrate",
            "resprate",
            "respiration_rate",
            "resp_rate",
            "respiration"
        ],

        "blood_pressure": [
            "systemicsystolic",
            "systolicbp",
            "systolic_bp",
            "noninvasivesystolic",
            "bloodpressure",
            "blood_pressure",
            "bp"
        ],

        "temperature": [
            "temperature",
            "temp"
        ],
    }

    lower_cols = {
        col: col.lower()
        for col in df.columns
    }

    detected_columns = {}

    for standard_name, keywords in column_keywords.items():

        match_found = None

        for original_col, lower_col in lower_cols.items():

            if any(
                keyword in lower_col
                for keyword in keywords
            ):
                match_found = original_col
                break

        if match_found is not None:
            detected_columns[standard_name] = match_found

    print("\n" + "=" * 70)
    print("DETECTED COLUMN MAPPING")
    print("(standardized_name -> actual_column)")
    print("=" * 70)
    print(detected_columns)

    # ------------------------------------------------------------------
    # 5. Keep relevant columns
    # ------------------------------------------------------------------

    columns_to_keep = list(
        detected_columns.values()
    )

    if len(columns_to_keep) == 0:

        raise ValueError(
            "None of the expected ICU variables were found in this CSV. "
            "Please check the column names of the provided file."
        )

    df_selected = df[
        columns_to_keep
    ].copy()

    # ------------------------------------------------------------------
    # 6. Rename selected columns
    # ------------------------------------------------------------------

    rename_map = {
        actual_col: standard_name
        for standard_name, actual_col
        in detected_columns.items()
    }

    df_selected = df_selected.rename(
        columns=rename_map
    )

    print(
        "\nColumns kept and renamed for this project:"
    )

    print(
        list(df_selected.columns)
    )

    # ------------------------------------------------------------------
    # 7. Keep time as numeric ICU offset
    # ------------------------------------------------------------------

    if "time" in df_selected.columns:

        # eICU observationoffset represents
        # minutes from ICU admission.

        df_selected["time"] = pd.to_numeric(
            df_selected["time"],
            errors="coerce"
        )

        print(
            "\nTime column kept as numeric ICU offset "
            "(minutes from ICU admission)."
        )

    # ------------------------------------------------------------------
    # 8. Sort by patient_id and time
    # ------------------------------------------------------------------

    sort_columns = [
        col
        for col in [
            "patient_id",
            "time"
        ]
        if col in df_selected.columns
    ]

    if sort_columns:

        df_selected = df_selected.sort_values(
            by=sort_columns
        ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 9. Handle missing values
    # ------------------------------------------------------------------

    vital_sign_columns = [
        col
        for col in [
            "heart_rate",
            "spo2",
            "respiratory_rate",
            "blood_pressure",
            "temperature"
        ]
        if col in df_selected.columns
    ]

    missing_percentages = {}

    if vital_sign_columns:

        for col in vital_sign_columns:

            pct_missing = (
                df_selected[col].isnull().mean()
                * 100
            )

            missing_percentages[col] = round(
                pct_missing,
                2
            )

    # ------------------------------------------------------------------
    # 10. Remove exact duplicate observations
    # ------------------------------------------------------------------

    rows_before = df_selected.shape[0]

    df_selected = (
        df_selected
        .drop_duplicates()
        .reset_index(drop=True)
    )

    rows_after = df_selected.shape[0]

    duplicates_removed = (
        rows_before - rows_after
    )

    # ------------------------------------------------------------------
    # 11. Print clean summary
    # ------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("SUMMARY AFTER DATA PREPARATION")
    print("=" * 70)

    if "patient_id" in df_selected.columns:

        n_unique_patients = (
            df_selected["patient_id"].nunique()
        )

        print(
            f"Number of unique patients: "
            f"{n_unique_patients}"
        )

    else:

        print(
            "Patient identifier column was not found "
            "in this dataset."
        )

    print(
        f"Number of observations (rows): "
        f"{df_selected.shape[0]}"
    )

    print(
        f"Exact duplicate rows removed: "
        f"{duplicates_removed}"
    )

    if "time" in df_selected.columns:

        print(
            f"Time range: "
            f"{df_selected['time'].min()} "
            f"to "
            f"{df_selected['time'].max()}"
        )

    else:

        print(
            "Time column was not found "
            "in this dataset."
        )

    print(
        "\nMissing value percentages "
        "for available vital signs:"
    )

    if missing_percentages:

        for col, pct in missing_percentages.items():

            print(
                f"  - {col}: {pct}%"
            )

    else:

        print(
            "  No vital-sign columns were "
            "detected in this dataset."
        )

    print(
        "\nAvailable vital-sign columns "
        "in the prepared DataFrame:"
    )

    print(
        vital_sign_columns
        if vital_sign_columns
        else "None detected"
    )

    # ------------------------------------------------------------------
    # 12. Return prepared DataFrame
    # ------------------------------------------------------------------

    return df_selected


def compute_vital_sign_statistics(df):
    """
    Compute basic descriptive statistics for ICU vital signs
    using NumPy.
    """

    candidate_vital_signs = [
        "heart_rate",
        "spo2",
        "respiratory_rate",
        "blood_pressure",
        "temperature",
    ]

    print("\n" + "=" * 70)
    print(
        "STATISTICAL ANALYSIS OF VITAL SIGNS (NumPy)"
    )
    print("=" * 70)

    results = {}

    for column_name in candidate_vital_signs:

        if column_name not in df.columns:

            print(
                f"\nColumn not available: "
                f"{column_name}"
            )

            continue

        numeric_values = pd.to_numeric(
            df[column_name],
            errors="coerce"
        ).to_numpy(dtype=float)

        valid_count = np.sum(
            ~np.isnan(numeric_values)
        )

        if valid_count == 0:

            print(
                f"\n{column_name}: no valid "
                "(non-missing) observations available."
            )

            results[column_name] = {
                "count": 0,
                "mean": np.nan,
                "median": np.nan,
                "min": np.nan,
                "max": np.nan,
                "std": np.nan,
                "p25": np.nan,
                "p75": np.nan,
            }

            continue

        mean_value = np.nanmean(
            numeric_values
        )

        median_value = np.nanmedian(
            numeric_values
        )

        min_value = np.nanmin(
            numeric_values
        )

        max_value = np.nanmax(
            numeric_values
        )

        std_value = np.nanstd(
            numeric_values
        )

        p25_value = np.nanpercentile(
            numeric_values,
            25
        )

        p75_value = np.nanpercentile(
            numeric_values,
            75
        )

        results[column_name] = {
            "count": int(valid_count),
            "mean": mean_value,
            "median": median_value,
            "min": min_value,
            "max": max_value,
            "std": std_value,
            "p25": p25_value,
            "p75": p75_value,
        }

        print(
            f"\n--- {column_name} ---"
        )

        print(
            f"Valid observations : "
            f"{valid_count}"
        )

        print(
            f"Mean               : "
            f"{mean_value:.2f}"
        )

        print(
            f"Median             : "
            f"{median_value:.2f}"
        )

        print(
            f"Minimum            : "
            f"{min_value:.2f}"
        )

        print(
            f"Maximum            : "
            f"{max_value:.2f}"
        )

        print(
            f"Standard deviation : "
            f"{std_value:.2f}"
        )

        print(
            f"25th percentile    : "
            f"{p25_value:.2f}"
        )

        print(
            f"75th percentile    : "
            f"{p75_value:.2f}"
        )

        print(
            f"Interpretation: {column_name} "
            f"has a mean of {mean_value:.2f} "
            f"and a standard deviation of "
            f"{std_value:.2f}, based on "
            f"{valid_count} valid observations."
        )

    return results


def create_static_visualizations(df):

    print("\n" + "=" * 70)
    print(
        "STATIC DATA VISUALIZATION (Matplotlib)"
    )
    print("=" * 70)

    vital_signs = [
        "heart_rate",
        "spo2",
        "respiratory_rate",
        "blood_pressure",
        "temperature"
    ]

    available_vitals = [
        v
        for v in vital_signs
        if v in df.columns
    ]

    if not available_vitals:

        print(
            "No vital-sign columns are available "
            "- skipping all visualizations."
        )

        return

    # ------------------------------------------------------------------
    # 1. Histograms
    # ------------------------------------------------------------------

    print("\n--- Creating histograms ---")

    for vital in available_vitals:

        valid_data = (
            df[vital]
            .dropna()
        )

        if valid_data.empty:

            print(
                f"Cannot create histogram for "
                f"'{vital}': no valid data."
            )

            continue

        plt.figure(
            figsize=(6, 4)
        )

        plt.hist(
            valid_data,
            bins=30,
            color="steelblue",
            edgecolor="black"
        )

        plt.title(
            f"Histogram of {vital}"
        )

        plt.xlabel(vital)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.show()

    # ------------------------------------------------------------------
    # 2. Boxplots
    # ------------------------------------------------------------------

    print("\n--- Creating boxplots ---")

    box_data = []
    box_labels = []

    for vital in available_vitals:

        valid_data = (
            df[vital]
            .dropna()
        )

        if not valid_data.empty:

            box_data.append(
                valid_data
            )

            box_labels.append(
                vital
            )

        else:

            print(
                f"Cannot include '{vital}' "
                "in boxplot."
            )

    if box_data:

        plt.figure(
            figsize=(8, 5)
        )

        plt.boxplot(
            box_data,
            tick_labels=box_labels,
            showmeans=True
        )

        plt.title(
            "Distribution of ICU Vital Signs"
        )

        plt.ylabel("Value")

        plt.tight_layout()

        plt.show()

    else:

        print(
            "Cannot create boxplots."
        )

    # ------------------------------------------------------------------
    # 3. Patient vital-sign trends
    # ------------------------------------------------------------------

    print(
        "\n--- Creating patient "
        "vital-sign trend plots ---"
    )

    if (
        "patient_id" not in df.columns
        or "time" not in df.columns
    ):

        print(
            "Cannot create patient trend plots: "
            "'patient_id' or 'time' column is missing."
        )

    else:

        observation_counts = (
            df["patient_id"]
            .value_counts()
        )

        if observation_counts.empty:

            print(
                "Cannot create patient trend plots."
            )

        else:

            selected_patient = (
                observation_counts.index[0]
            )

            print(
                f"Automatically selected patient "
                f"'{selected_patient}' "
                f"({observation_counts.iloc[0]} "
                "observations) for the trend plots."
            )

            patient_df = (
                df[
                    df["patient_id"]
                    == selected_patient
                ]
                .sort_values("time")
            )

            for vital in available_vitals:

                trend_data = (
                    patient_df[
                        ["time", vital]
                    ]
                    .dropna()
                )

                if trend_data.empty:

                    print(
                        f"Cannot plot trend for "
                        f"'{vital}': no valid data "
                        "for this patient."
                    )

                    continue

                plt.figure(
                    figsize=(8, 4)
                )

                plt.plot(
                    trend_data["time"],
                    trend_data[vital],
                    marker="o",
                    linestyle="-",
                    color="darkorange"
                )

                plt.title(
                    f"{vital} Trend for "
                    f"Patient {selected_patient}"
                )

                plt.xlabel(
                    "ICU Time (minutes)"
                )

                plt.ylabel(vital)

                plt.tight_layout()

                plt.show()

    # ------------------------------------------------------------------
    # 4. Correlation heatmap
    # ------------------------------------------------------------------

    print(
        "\n--- Creating correlation heatmap ---"
    )

    if len(available_vitals) < 2:

        print(
            "Cannot create correlation heatmap: "
            "need at least two vital-sign columns."
        )

    else:

        correlation_matrix = (
            df[available_vitals]
            .corr()
        )

        plt.figure(
            figsize=(6, 6)
        )

        heatmap = plt.imshow(
            correlation_matrix,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        plt.colorbar(
            heatmap,
            label="Correlation coefficient"
        )

        plt.xticks(
            range(len(available_vitals)),
            available_vitals,
            rotation=45,
            ha="right"
        )

        plt.yticks(
            range(len(available_vitals)),
            available_vitals
        )

        plt.title(
            "Correlation Between ICU Vital Signs"
        )

        for row in range(
            len(available_vitals)
        ):

            for col in range(
                len(available_vitals)
            ):

                value = (
                    correlation_matrix
                    .iloc[row, col]
                )

                plt.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="black"
                )

        plt.tight_layout()

        plt.show()

    # ------------------------------------------------------------------
    # 5. Top 10 patients
    # ------------------------------------------------------------------

    print(
        "\n--- Creating patient "
        "observation count chart ---"
    )

    if "patient_id" not in df.columns:

        print(
            "Cannot create patient observation "
            "count chart."
        )

    else:

        top_10_patients = (
            df["patient_id"]
            .value_counts()
            .head(10)
        )

        if top_10_patients.empty:

            print(
                "Cannot create patient observation "
                "count chart."
            )

        else:

            plt.figure(
                figsize=(8, 5)
            )

            plt.bar(
                top_10_patients.index.astype(str),
                top_10_patients.values,
                color="teal"
            )

            plt.title(
                "Top 10 Patients by Number "
                "of Vital-Sign Observations"
            )

            plt.xlabel("Patient ID")

            plt.ylabel(
                "Number of Observations"
            )

            plt.xticks(
                rotation=45,
                ha="right"
            )

            plt.tight_layout()

            plt.show()


def generate_interactive_charts(df):

    print("\n" + "=" * 70)
    print(
        "INTERACTIVE DATA VISUALIZATION (Plotly)"
    )
    print("=" * 70)

    vital_signs = [
        "heart_rate",
        "spo2",
        "respiratory_rate",
        "blood_pressure",
        "temperature"
    ]

    available_vitals = [
        vital
        for vital in vital_signs
        if vital in df.columns
    ]

    # ------------------------------------------------------------------
    # Chart 1 - Interactive heart-rate trend
    # ------------------------------------------------------------------

    print(
        "\n--- Creating interactive "
        "patient vital-sign chart ---"
    )

    if (
        "patient_id" not in df.columns
        or "time" not in df.columns
    ):

        print(
            "Cannot create patient trend chart."
        )

    elif "heart_rate" not in df.columns:

        print(
            "Cannot create heart-rate trend chart."
        )

    else:

        observation_counts = (
            df["patient_id"]
            .value_counts()
        )

        if observation_counts.empty:

            print(
                "No patient observations available."
            )

        else:

            selected_patient = (
                observation_counts.index[0]
            )

            print(
                f"Selected patient: "
                f"{selected_patient} "
                f"({observation_counts.iloc[0]} "
                "observations)"
            )

            patient_df = df[
                df["patient_id"]
                == selected_patient
            ][
                ["time", "heart_rate"]
            ].dropna()

            patient_df = (
                patient_df
                .sort_values("time")
            )

            if patient_df.empty:

                print(
                    "Cannot create chart: "
                    "no valid heart-rate observations "
                    "for this patient."
                )

            else:

                fig = px.line(
                    patient_df,
                    x="time",
                    y="heart_rate",
                    markers=True,
                    title=(
                        f"Interactive Heart Rate Trend - "
                        f"Patient {selected_patient}"
                    ),
                    labels={
                        "time":
                            "ICU Time (minutes)",
                        "heart_rate":
                            "Heart Rate (BPM)"
                    }
                )

                fig.show()

    # ------------------------------------------------------------------
    # Chart 2 - Average vital-sign values
    # ------------------------------------------------------------------

    print(
        "\n--- Creating interactive "
        "vital-sign comparison chart ---"
    )

    if not available_vitals:

        print(
            "Cannot create vital-sign comparison chart."
        )

    else:

        average_values = []

        for vital in available_vitals:

            mean_value = (
                df[vital].mean()
            )

            average_values.append({
                "Vital Sign": vital,
                "Average Value": mean_value
            })

        average_df = pd.DataFrame(
            average_values
        )

        fig = px.bar(
            average_df,
            x="Vital Sign",
            y="Average Value",
            title="Average ICU Vital-Sign Values",
            text_auto=".2f"
        )

        fig.show()

    print(
        "\nInteractive Plotly charts "
        "created successfully."
    )


# ----------------------------------------------------------------------
# Prompt 5: Print final analysis summary
# ----------------------------------------------------------------------

def print_analysis_summary(stats, df):

    print("\n" + "=" * 70)
    print(
        "EARLY PATIENT DETERIORATION "
        "PREDICTION IN ICU"
    )
    print("ANALYSIS SUMMARY")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Dataset Summary
    # ------------------------------------------------------------------

    print("\nDataset Summary")
    print("-" * 70)

    total_patients = (
        df["patient_id"].nunique()
    )

    total_observations = len(df)

    vital_sign_columns = [
        column
        for column in [
            "heart_rate",
            "spo2",
            "respiratory_rate",
            "blood_pressure",
            "temperature"
        ]
        if column in df.columns
    ]

    print(
        f"Total ICU Patients        : "
        f"{total_patients}"
    )

    print(
        f"Total Observations        : "
        f"{total_observations}"
    )

    print(
        f"Number of Vital Signs     : "
        f"{len(vital_sign_columns)}"
    )

    if "time" in df.columns:

        print(
            f"Time Range (minutes)      : "
            f"{df['time'].min()} "
            f"to "
            f"{df['time'].max()}"
        )

    # ------------------------------------------------------------------
    # Vital-Sign Summary
    # ------------------------------------------------------------------

    print("\nVital-Sign Summary")
    print("-" * 70)

    for vital_sign, values in stats.items():

        print(
            f"\nVital Sign               : "
            f"{vital_sign}"
        )

        # FIXED: Prompt 2 stores this as "count"
        print(
            f"Valid Observations       : "
            f"{values['count']}"
        )

        print(
            f"Mean                     : "
            f"{values['mean']:.2f}"
        )

        print(
            f"Median                   : "
            f"{values['median']:.2f}"
        )

        print(
            f"Minimum                  : "
            f"{values['min']:.2f}"
        )

        print(
            f"Maximum                  : "
            f"{values['max']:.2f}"
        )

        print(
            f"Standard Deviation       : "
            f"{values['std']:.2f}"
        )

    # ------------------------------------------------------------------
    # Visualization Summary
    # ------------------------------------------------------------------

    print("\nVisualization Summary")
    print("-" * 70)

    print(
        "Static Matplotlib Charts  : Completed"
    )

    print(
        "Interactive Plotly Charts : Completed"
    )

    # ------------------------------------------------------------------
    # Final message
    # ------------------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "Analysis completed successfully."
    )

    print(
        "The prepared ICU time-series data "
        "is ready for the next stage:"
    )

    print(
        "feature engineering and "
        "machine-learning prediction."
    )

    print("=" * 70)


# ----------------------------------------------------------------------
# Main / Test Section
# ----------------------------------------------------------------------

if __name__ == "__main__":

    csv_filepath = "data/vitalPeriodic.csv"

    try:

        # Step 1: Load and prepare data
        prepared_df = load_and_prepare_data(
            csv_filepath
        )

        # Step 2: NumPy statistical analysis
        vital_sign_statistics = (
            compute_vital_sign_statistics(
                prepared_df
            )
        )

        # Step 3: Matplotlib visualizations
        create_static_visualizations(
            prepared_df
        )

        # Step 4: Interactive Plotly visualizations
        generate_interactive_charts(
            prepared_df
        )

        # Step 5: Final analysis summary
        print_analysis_summary(
            vital_sign_statistics,
            prepared_df
        )

    except FileNotFoundError:

        print(
            f"\nCould not find the file "
            f"'{csv_filepath}'. "
            "Please update 'csv_filepath' "
            "in the test section at the bottom "
            "of analysis.py to point to your "
            "actual eICU CSV file."
        )