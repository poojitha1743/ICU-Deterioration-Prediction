# ============================================================
# RISK EXPLANATION MODULE
# ICU Early Patient Deterioration Prediction
# ============================================================


# ============================================================
# DEMO INTERPRETATION RANGES
# ============================================================
# These ranges are used only for educational/demo explanations.
# They are NOT clinical diagnostic thresholds.


EXPLANATION_RANGES = {

    "Heart Rate": {
        "low": 60,
        "high": 100
    },

    "SpO2": {
        "low": 95,
        "high": 100
    },

    "Respiratory Rate": {
        "low": 12,
        "high": 20
    },

    "Systolic Blood Pressure": {
        "low": 90,
        "high": 140
    },

    "Temperature": {
        "low": 36.0,
        "high": 38.0
    }
}


# ============================================================
# GENERATE VITAL-SIGN INTERPRETATION
# ============================================================

def interpret_vital(
    vital_name,
    value
):
    """
    Generate a simple educational interpretation
    for one vital sign.
    """

    if value is None:

        return (
            f"{vital_name}: No value available."
        )


    range_info = EXPLANATION_RANGES[
        vital_name
    ]


    low = range_info[
        "low"
    ]

    high = range_info[
        "high"
    ]


    if value < low:

        return (
            f"{vital_name}: {value:.2f} "
            f"(below the demo reference range "
            f"{low}–{high})"
        )


    elif value > high:

        return (
            f"{vital_name}: {value:.2f} "
            f"(above the demo reference range "
            f"{low}–{high})"
        )


    else:

        return (
            f"{vital_name}: {value:.2f} "
            f"(within the demo reference range "
            f"{low}–{high})"
        )


# ============================================================
# GENERATE RISK EXPLANATION
# ============================================================

def generate_risk_explanation(
    df,
    probability,
    threshold
):
    """
    Generate an educational explanation from the entered
    vital-sign observations and model probability.

    This function does NOT claim that a vital sign causes
    the model prediction.
    """

    explanations = []


    # --------------------------------------------------------
    # Calculate averages
    # --------------------------------------------------------

    avg_heart_rate = df[
        "Heart Rate"
    ].mean()


    avg_spo2 = df[
        "SpO2"
    ].mean()


    avg_respiratory_rate = df[
        "Respiratory Rate"
    ].mean()


    avg_blood_pressure = df[
        "Systolic Blood Pressure"
    ].mean()


    avg_temperature = df[
        "Temperature"
    ].mean()


    min_spo2 = df[
        "SpO2"
    ].min()


    max_heart_rate = df[
        "Heart Rate"
    ].max()


    min_heart_rate = df[
        "Heart Rate"
    ].min()


    max_respiratory_rate = df[
        "Respiratory Rate"
    ].max()


    min_respiratory_rate = df[
        "Respiratory Rate"
    ].min()


    # --------------------------------------------------------
    # Vital-sign interpretations
    # --------------------------------------------------------

    explanations.append(
        interpret_vital(
            "Heart Rate",
            avg_heart_rate
        )
    )


    explanations.append(
        interpret_vital(
            "SpO2",
            avg_spo2
        )
    )


    explanations.append(
        interpret_vital(
            "Respiratory Rate",
            avg_respiratory_rate
        )
    )


    explanations.append(
        interpret_vital(
            "Systolic Blood Pressure",
            avg_blood_pressure
        )
    )


    explanations.append(
        interpret_vital(
            "Temperature",
            avg_temperature
        )
    )


    # --------------------------------------------------------
    # Variability information
    # --------------------------------------------------------

    heart_rate_std = df[
        "Heart Rate"
    ].std()


    respiratory_rate_std = df[
        "Respiratory Rate"
    ].std()


    if heart_rate_std != heart_rate_std:

        heart_rate_std = 0.0


    if respiratory_rate_std != respiratory_rate_std:

        respiratory_rate_std = 0.0


    # --------------------------------------------------------
    # Overall observation
    # --------------------------------------------------------

    if probability >= threshold:

        prediction_message = (
            f"The model probability "
            f"({probability * 100:.2f}%) is at or above "
            f"the selected threshold "
            f"({threshold * 100:.0f}%)."
        )

    else:

        prediction_message = (
            f"The model probability "
            f"({probability * 100:.2f}%) is below "
            f"the selected threshold "
            f"({threshold * 100:.0f}%)."
        )


    # --------------------------------------------------------
    # Build summary
    # --------------------------------------------------------

    summary = {

        "average_heart_rate":
            avg_heart_rate,

        "average_spo2":
            avg_spo2,

        "average_respiratory_rate":
            avg_respiratory_rate,

        "average_blood_pressure":
            avg_blood_pressure,

        "average_temperature":
            avg_temperature,

        "minimum_spo2":
            min_spo2,

        "minimum_heart_rate":
            min_heart_rate,

        "maximum_heart_rate":
            max_heart_rate,

        "minimum_respiratory_rate":
            min_respiratory_rate,

        "maximum_respiratory_rate":
            max_respiratory_rate,

        "heart_rate_variability":
            heart_rate_std,

        "respiratory_rate_variability":
            respiratory_rate_std,

        "prediction_message":
            prediction_message,

        "vital_interpretations":
            explanations
    }


    return summary


# ============================================================
# CREATE TEXT SUMMARY
# ============================================================

def create_observation_summary(
    explanation
):
    """
    Convert the generated explanation into a simple
    human-readable summary.
    """

    lines = []


    lines.append(
        "The entered ICU observations were summarized "
        "using basic statistical features."
    )


    lines.append(
        f"Average heart rate: "
        f"{explanation['average_heart_rate']:.2f}"
    )


    lines.append(
        f"Average SpO2: "
        f"{explanation['average_spo2']:.2f}%"
    )


    lines.append(
        f"Minimum SpO2: "
        f"{explanation['minimum_spo2']:.2f}%"
    )


    lines.append(
        f"Average respiratory rate: "
        f"{explanation['average_respiratory_rate']:.2f}"
    )


    lines.append(
        f"Average systolic blood pressure: "
        f"{explanation['average_blood_pressure']:.2f}"
    )


    lines.append(
        f"Average temperature: "
        f"{explanation['average_temperature']:.2f} °C"
    )


    lines.append(
        f"Heart rate variability: "
        f"{explanation['heart_rate_variability']:.2f}"
    )


    lines.append(
        f"Respiratory rate variability: "
        f"{explanation['respiratory_rate_variability']:.2f}"
    )


    lines.append(
        explanation["prediction_message"]
    )


    lines.append(
        "These observations describe the entered data and "
        "do not establish medical causation."
    )


    return "\n".join(
        lines
    )


# ============================================================
# TEST FUNCTION
# ============================================================

if __name__ == "__main__":

    print(
        "=" * 60
    )

    print(
        "RISK EXPLANATION MODULE TEST"
    )

    print(
        "=" * 60
    )


    print(
        "\nThis module provides functions for the Streamlit app."
    )


    print(
        "\nAvailable functions:"
    )

    print(
        "1. interpret_vital()"
    )

    print(
        "2. generate_risk_explanation()"
    )

    print(
        "3. create_observation_summary()"
    )


    print(
        "\nRisk explanation module is ready."
    )

    print(
        "=" * 60
    )