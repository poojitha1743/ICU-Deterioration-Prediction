import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import joblib


from risk_explanation import (
    generate_risk_explanation,
    create_observation_summary
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ICU Deterioration Prediction",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

API_URL = "http://127.0.0.1:8000"

MODEL_PATH = "final_model.pkl"
FEATURE_INFO_PATH = "feature_info.pkl"
EVALUATION_PATH = "evaluation_info.pkl"
COMPARISON_PATH = "model_comparison.pkl"


# ============================================================
# VALIDATION RANGES
# ============================================================

VALIDATION_RANGES = {

    "Heart Rate": (30, 220),

    "SpO2": (50, 100),

    "Respiratory Rate": (5, 80),

    "Systolic Blood Pressure": (50, 250),

    "Temperature": (30, 45)
}


# ============================================================
# LOAD MODEL INFORMATION
# ============================================================

@st.cache_resource
def load_model_information():

    model = joblib.load(
        MODEL_PATH
    )

    feature_info = joblib.load(
        FEATURE_INFO_PATH
    )

    evaluation_info = joblib.load(
        EVALUATION_PATH
    )

    comparison_info = joblib.load(
        COMPARISON_PATH
    )

    return (
        model,
        feature_info,
        evaluation_info,
        comparison_info
    )


model, feature_info, evaluation_info, comparison_info = (
    load_model_information()
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def get_evaluation_value(
    info,
    possible_keys,
    default=None
):

    for key in possible_keys:

        if key in info:

            return info[key]

    return default


# ============================================================
# EVALUATION METRICS
# ============================================================

if "metrics" in evaluation_info:

    evaluation_metrics = evaluation_info[
        "metrics"
    ]

else:

    evaluation_metrics = {

        "accuracy": get_evaluation_value(
            evaluation_info,
            ["accuracy"]
        ),

        "precision": get_evaluation_value(
            evaluation_info,
            ["precision"]
        ),

        "recall": get_evaluation_value(
            evaluation_info,
            ["recall"]
        ),

        "f1": get_evaluation_value(
            evaluation_info,
            ["f1", "f1_score"]
        ),

        "roc_auc": get_evaluation_value(
            evaluation_info,
            ["roc_auc", "roc_auc_score"]
        )
    }


# ============================================================
# OTHER EVALUATION INFORMATION
# ============================================================

evaluation_threshold = get_evaluation_value(
    evaluation_info,
    ["threshold"],
    feature_info.get(
        "threshold",
        0.40
    )
)


confusion_matrix_data = get_evaluation_value(
    evaluation_info,
    [
        "confusion_matrix",
        "cm"
    ],
    [[0, 0], [0, 0]]
)


fpr_data = get_evaluation_value(
    evaluation_info,
    ["fpr"],
    []
)


tpr_data = get_evaluation_value(
    evaluation_info,
    ["tpr"],
    []
)


dataset_shape = get_evaluation_value(
    evaluation_info,
    ["dataset_shape"],
    None
)


# ============================================================
# APPLICATION TITLE
# ============================================================

st.title(
    "🏥 Early Patient Deterioration Prediction in ICU"
)


st.write(
    """
    This educational project uses early ICU vital-sign measurements
    and a Random Forest machine-learning model to estimate the
    probability of eventual in-hospital mortality.
    """
)


# ============================================================
# DISCLAIMER
# ============================================================

st.warning(
    """
    ⚠️ Educational / research prototype only.

    This system is not a medical diagnostic tool and should not be
    used to make real clinical decisions.

    The risk categories and validation ranges shown in this
    application are demonstration choices and are not clinically
    validated.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "⚙️ Observation Settings"
)


num_observations = st.sidebar.number_input(
    "Number of observations",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)


st.sidebar.write(
    "Observation time should be between 0 and 360 minutes."
)


st.sidebar.info(
    """
    The model uses the first 6 hours of ICU observations.

    Each vital sign contributes:

    • Mean
    • Minimum
    • Maximum
    • Standard deviation
    • Last value

    Total ML features = 25
    """
)


# ============================================================
# INPUT SECTION
# ============================================================

st.header(
    "📝 Enter ICU Vital-Sign Observations"
)


st.write(
    """
    Enter one or more measurements from the first six hours of ICU
    observation.
    """
)


observations = []


for i in range(
    int(num_observations)
):

    st.subheader(
        f"Observation {i + 1}"
    )

    col1, col2, col3 = st.columns(3)


    with col1:

        observation_time = st.number_input(
            "Time (minutes)",
            min_value=0.0,
            max_value=360.0,
            value=float(
                min(i * 60, 360)
            ),
            step=1.0,
            key=f"time_{i}"
        )


        heart_rate = st.number_input(
            "Heart Rate",
            min_value=0.0,
            max_value=300.0,
            value=80.0,
            step=1.0,
            key=f"hr_{i}"
        )


    with col2:

        spo2 = st.number_input(
            "SpO2 (%)",
            min_value=0.0,
            max_value=100.0,
            value=97.0,
            step=1.0,
            key=f"spo2_{i}"
        )


        respiratory_rate = st.number_input(
            "Respiratory Rate",
            min_value=0.0,
            max_value=200.0,
            value=18.0,
            step=1.0,
            key=f"rr_{i}"
        )


    with col3:

        blood_pressure = st.number_input(
            "Systolic Blood Pressure",
            min_value=-50.0,
            max_value=400.0,
            value=120.0,
            step=1.0,
            key=f"bp_{i}"
        )


        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            max_value=110.0,
            value=37.0,
            step=0.1,
            key=f"temp_{i}"
        )


    observations.append(
        {

            "Time": observation_time,

            "Heart Rate": heart_rate,

            "SpO2": spo2,

            "Respiratory Rate":
                respiratory_rate,

            "Systolic Blood Pressure":
                blood_pressure,

            "Temperature":
                temperature
        }
    )


# ============================================================
# CREATE INPUT DATAFRAME
# ============================================================

input_df = pd.DataFrame(
    observations
)


# ============================================================
# SORT INPUT BY TIME
# ============================================================

input_df = input_df.sort_values(
    by="Time"
).reset_index(
    drop=True
)


# ============================================================
# DISPLAY INPUT DATA
# ============================================================

st.subheader(
    "📋 Entered Observations"
)


st.dataframe(
    input_df,
    width="stretch"
)


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate_input_data(df):

    errors = []

    warnings = []


    if df.empty:

        errors.append(
            "No observations were entered."
        )

        return errors, warnings


    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    if df.isnull().any().any():

        errors.append(
            "Please provide values for all vital signs."
        )


    # --------------------------------------------------------
    # Time validation
    # --------------------------------------------------------

    if (
        (df["Time"] < 0).any()
        or
        (df["Time"] > 360).any()
    ):

        errors.append(
            "Observation time must be between 0 and 360 minutes."
        )


    # --------------------------------------------------------
    # Duplicate time warning
    # --------------------------------------------------------

    if df["Time"].duplicated().any():

        warnings.append(
            "Two or more observations have the same time."
        )


    # --------------------------------------------------------
    # Vital-sign validation
    # --------------------------------------------------------

    for column, (
        minimum,
        maximum
    ) in VALIDATION_RANGES.items():

        if (
            (df[column] < minimum).any()
            or
            (df[column] > maximum).any()
        ):

            errors.append(
                f"{column} should be between "
                f"{minimum} and {maximum}."
            )


    # --------------------------------------------------------
    # Negative values
    # --------------------------------------------------------

    for column in [

        "Heart Rate",

        "SpO2",

        "Respiratory Rate",

        "Temperature"
    ]:

        if (
            df[column] < 0
        ).any():

            errors.append(
                f"{column} cannot be negative."
            )


    return errors, warnings


# ============================================================
# VALIDATE INPUT
# ============================================================

errors, warnings = validate_input_data(
    input_df
)


if errors:

    st.error(
        "❌ Please correct the following input errors:"
    )

    for error in errors:

        st.write(
            f"• {error}"
        )

else:

    st.success(
        "✅ Input validation passed."
    )


if warnings:

    for warning in warnings:

        st.warning(
            f"⚠️ {warning}"
        )


# ============================================================
# VITAL SIGN TRENDS
# ============================================================

st.header(
    "📈 Vital-Sign Trends"
)


st.write(
    """
    The following charts show how the entered vital signs change
    over time.
    """
)


trend_col1, trend_col2 = st.columns(2)


with trend_col1:

    fig_hr = px.line(
        input_df,
        x="Time",
        y="Heart Rate",
        markers=True,
        title="❤️ Heart Rate"
    )


    fig_hr.update_xaxes(
        range=[0, 360],
        title="Time (minutes)"
    )


    fig_hr.update_yaxes(
        title="Heart Rate"
    )


    st.plotly_chart(
        fig_hr,
        width="stretch"
    )


with trend_col2:

    fig_spo2 = px.line(
        input_df,
        x="Time",
        y="SpO2",
        markers=True,
        title="🫁 SpO2"
    )


    fig_spo2.update_xaxes(
        range=[0, 360],
        title="Time (minutes)"
    )


    fig_spo2.update_yaxes(
        title="SpO2 (%)"
    )


    st.plotly_chart(
        fig_spo2,
        width="stretch"
    )


trend_col3, trend_col4 = st.columns(2)


with trend_col3:

    fig_rr = px.line(
        input_df,
        x="Time",
        y="Respiratory Rate",
        markers=True,
        title="🌬️ Respiratory Rate"
    )


    fig_rr.update_xaxes(
        range=[0, 360],
        title="Time (minutes)"
    )


    fig_rr.update_yaxes(
        title="Breaths / minute"
    )


    st.plotly_chart(
        fig_rr,
        width="stretch"
    )


with trend_col4:

    fig_bp = px.line(
        input_df,
        x="Time",
        y="Systolic Blood Pressure",
        markers=True,
        title="🩸 Systolic Blood Pressure"
    )


    fig_bp.update_xaxes(
        range=[0, 360],
        title="Time (minutes)"
    )


    fig_bp.update_yaxes(
        title="Blood Pressure"
    )


    st.plotly_chart(
        fig_bp,
        width="stretch"
    )


fig_temp = px.line(
    input_df,
    x="Time",
    y="Temperature",
    markers=True,
    title="🌡️ Temperature"
)


fig_temp.update_xaxes(
    range=[0, 360],
    title="Time (minutes)"
)


fig_temp.update_yaxes(
    title="Temperature (°C)"
)


st.plotly_chart(
    fig_temp,
    width="stretch"
)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def calculate_features(df):

    features = {}


    vital_columns = {

        "Heart Rate":
            "heart_rate",

        "SpO2":
            "spo2",

        "Respiratory Rate":
            "respiratory_rate",

        "Systolic Blood Pressure":
            "blood_pressure",

        "Temperature":
            "temperature"
    }


    for display_name, feature_name in vital_columns.items():

        values = df[
            display_name
        ].astype(float)


        features[
            f"{feature_name}_mean"
        ] = values.mean()


        features[
            f"{feature_name}_min"
        ] = values.min()


        features[
            f"{feature_name}_max"
        ] = values.max()


        std_value = values.std()


        if pd.isna(std_value):

            std_value = 0.0


        features[
            f"{feature_name}_std"
        ] = std_value


        features[
            f"{feature_name}_last"
        ] = values.iloc[-1]


    return features


# ============================================================
# PREDICTION SECTION
# ============================================================

st.header(
    "🤖 ICU Mortality Prediction"
)


st.write(
    """
    Click the button below to generate the 25 machine-learning
    features and send them to the FastAPI prediction backend.
    """
)


if st.button(
    "🔮 Predict Patient Risk",
    width="stretch"
):


    if errors:

        st.error(
            "Prediction cannot be performed until the input errors are corrected."
        )

        st.stop()


    # ========================================================
    # CALCULATE FEATURES
    # ========================================================

    features = calculate_features(
        input_df
    )


    feature_df = pd.DataFrame(
        [features]
    )


    # ========================================================
    # FEATURE ORDER
    # ========================================================

    expected_features = feature_info[
        "feature_columns"
    ]


    for column in expected_features:

        if column not in feature_df.columns:

            feature_df[column] = None


    feature_df = feature_df[
        expected_features
    ]


    # ========================================================
    # DISPLAY FEATURES
    # ========================================================

    st.subheader(
        "🧮 Generated ML Features"
    )


    st.write(
        """
        The five vital signs are converted into 25 numerical
        features: mean, minimum, maximum, standard deviation,
        and last value.
        """
    )


    st.dataframe(
        feature_df.T.rename(
            columns={0: "Value"}
        ),
        width="stretch"
    )


    # ========================================================
    # FASTAPI REQUEST
    # ========================================================

    try:

        response = requests.post(
            f"{API_URL}/predict",
            json=features,
            timeout=30
        )


        if response.status_code != 200:

            st.error(
                "FastAPI prediction request failed."
            )

            st.code(
                response.text
            )

            st.stop()


        result = response.json()


    except requests.exceptions.ConnectionError:

        st.error(
            """
            ❌ Could not connect to the FastAPI server.

            Please start the backend using:

            py -m uvicorn main:app --reload
            """
        )

        st.stop()


    except Exception as e:

        st.error(
            f"Unexpected error: {e}"
        )

        st.stop()


    # ========================================================
    # RESULT VALUES
    # ========================================================

    prediction = result[
        "prediction"
    ]


    prediction_label = result[
        "prediction_label"
    ]


    probability = result[
        "probability_of_expired"
    ]


    threshold = result[
        "threshold"
    ]


    # ========================================================
    # PATIENT VITAL SUMMARY
    # ========================================================

    st.header(
        "📊 Patient Vital Summary"
    )


    avg_hr = input_df[
        "Heart Rate"
    ].mean()


    avg_spo2 = input_df[
        "SpO2"
    ].mean()


    avg_rr = input_df[
        "Respiratory Rate"
    ].mean()


    avg_bp = input_df[
        "Systolic Blood Pressure"
    ].mean()


    avg_temp = input_df[
        "Temperature"
    ].mean()


    min_spo2 = input_df[
        "SpO2"
    ].min()


    hr_variability = input_df[
        "Heart Rate"
    ].std()


    rr_variability = input_df[
        "Respiratory Rate"
    ].std()


    if pd.isna(hr_variability):

        hr_variability = 0.0


    if pd.isna(rr_variability):

        rr_variability = 0.0


    summary_col1, summary_col2, summary_col3, summary_col4 = (
        st.columns(4)
    )


    with summary_col1:

        st.metric(
            "Average Heart Rate",
            f"{avg_hr:.1f}"
        )


        st.metric(
            "Average SpO2",
            f"{avg_spo2:.1f}%"
        )


    with summary_col2:

        st.metric(
            "Average Respiratory Rate",
            f"{avg_rr:.1f}"
        )


        st.metric(
            "Minimum SpO2",
            f"{min_spo2:.1f}%"
        )


    with summary_col3:

        st.metric(
            "Average Blood Pressure",
            f"{avg_bp:.1f}"
        )


        st.metric(
            "Average Temperature",
            f"{avg_temp:.1f} °C"
        )


    with summary_col4:

        st.metric(
            "Heart Rate Variability",
            f"{hr_variability:.2f}"
        )


        st.metric(
            "Respiratory Rate Variability",
            f"{rr_variability:.2f}"
        )


    # ========================================================
    # PREDICTION RESULT
    # ========================================================

    st.header(
        "🎯 Prediction Result"
    )


    result_col1, result_col2, result_col3 = st.columns(3)


    with result_col1:

        st.metric(
            "Prediction",
            prediction_label
        )


    with result_col2:

        st.metric(
            "Probability of Expired",
            f"{probability * 100:.2f}%"
        )


    with result_col3:

        st.metric(
            "Prediction Threshold",
            f"{threshold * 100:.0f}%"
        )


    # ========================================================
    # PROBABILITY GAUGE
    # ========================================================

    st.subheader(
        "📈 Probability Gauge"
    )


    gauge_df = pd.DataFrame(
        {

            "Category":
                ["Probability"],

            "Value":
                [probability * 100]
        }
    )


    fig_gauge = px.bar(
        gauge_df,
        x="Value",
        y="Category",
        orientation="h",
        range_x=[0, 100],
        text="Value",
        title="Probability of Eventual In-Hospital Mortality"
    )


    fig_gauge.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="inside"
    )


    fig_gauge.add_vline(
        x=threshold * 100,
        line_width=3,
        line_dash="dash",
        annotation_text="40% Threshold",
        annotation_position="top"
    )


    fig_gauge.update_layout(
        xaxis_title="Probability (%)",
        yaxis_title=""
    )


    st.plotly_chart(
        fig_gauge,
        width="stretch"
    )


    # ========================================================
    # RISK CATEGORY
    # ========================================================

    if probability < 0.20:

        risk_category = "Low Risk"

    elif probability < threshold:

        risk_category = "Moderate Risk"

    else:

        risk_category = "High Risk"


    st.subheader(
        "⚠️ Risk Category"
    )


    if risk_category == "Low Risk":

        st.success(
            f"### 🟢 {risk_category}"
        )

        st.write(
            f"""
            The estimated probability of eventual in-hospital
            mortality is **{probability * 100:.2f}%**.

            This is below the demonstration moderate-risk boundary
            of 20%.
            """
        )


    elif risk_category == "Moderate Risk":

        st.warning(
            f"### 🟡 {risk_category}"
        )

        st.write(
            f"""
            The estimated probability of eventual in-hospital
            mortality is **{probability * 100:.2f}%**.

            This probability is below the model's **40% classification
            threshold**, but is above the demonstration low-risk
            boundary of 20%.
            """
        )


    else:

        st.error(
            f"### 🔴 {risk_category}"
        )

        st.write(
            f"""
            The estimated probability of eventual in-hospital
            mortality is **{probability * 100:.2f}%**.

            This probability is at or above the model's
            **40% classification threshold**.
            """
        )


    st.caption(
        """
        Risk categories are presentation/demo labels based on model
        probability. They are not clinically validated risk categories.
        """
    )


    # ========================================================
    # MODEL ASSESSMENT
    # ========================================================

    st.subheader(
        "🧾 Model Assessment"
    )


    if prediction == 1:

        st.error(
            f"""
            **Model Assessment: Expired**

            The model estimates a probability of
            **{probability * 100:.2f}%** for eventual in-hospital
            mortality.

            Because this probability is at or above the selected
            **{threshold * 100:.0f}% prediction threshold**, the
            model classifies the prediction as **Expired**.
            """
        )


    else:

        st.info(
            f"""
            **Model Assessment: Alive**

            The model estimates a probability of
            **{probability * 100:.2f}%** for eventual in-hospital
            mortality.

            Because this probability is below the selected
            **{threshold * 100:.0f}% prediction threshold**, the
            model classifies the prediction as **Alive**.
            """
        )


    st.caption(
        """
        This assessment describes the machine-learning model's
        classification only. It is not a clinical diagnosis or a
        prediction of an individual patient's medical outcome.
        """
    )


    # ========================================================
    # PATIENT RISK EXPLANATION
    # ========================================================

    st.header(
        "🔎 Patient Risk Explanation"
    )


    st.write(
        """
        This section provides a simple educational explanation
        of the entered vital-sign observations and the model
        probability.
        """
    )


    risk_explanation = generate_risk_explanation(
        input_df,
        probability,
        threshold
    )


    # ========================================================
    # VITAL SIGN OBSERVATIONS
    # ========================================================

    st.subheader(
        "📋 Vital-Sign Observations"
    )


    explanation_col1, explanation_col2 = st.columns(2)


    with explanation_col1:

        st.write(
            "❤️ Heart Rate"
        )


        st.write(
            f"Average: {risk_explanation['average_heart_rate']:.2f}"
        )


        st.write(
            f"Minimum: {risk_explanation['minimum_heart_rate']:.2f}"
        )


        st.write(
            f"Maximum: {risk_explanation['maximum_heart_rate']:.2f}"
        )


        st.write(
            "🫁 SpO2"
        )


        st.write(
            f"Average: {risk_explanation['average_spo2']:.2f}%"
        )


        st.write(
            f"Minimum: {risk_explanation['minimum_spo2']:.2f}%"
        )


        st.write(
            "🌬️ Respiratory Rate"
        )


        st.write(
            f"Average: {risk_explanation['average_respiratory_rate']:.2f}"
        )


        st.write(
            f"Minimum: {risk_explanation['minimum_respiratory_rate']:.2f}"
        )


        st.write(
            f"Maximum: {risk_explanation['maximum_respiratory_rate']:.2f}"
        )


    with explanation_col2:

        st.write(
            "🩸 Systolic Blood Pressure"
        )


        st.write(
            f"Average: {risk_explanation['average_blood_pressure']:.2f}"
        )


        st.write(
            "🌡️ Temperature"
        )


        st.write(
            f"Average: {risk_explanation['average_temperature']:.2f} °C"
        )


        st.write(
            "📈 Heart Rate Variability"
        )


        st.write(
            f"""
            Standard deviation:
            {risk_explanation['heart_rate_variability']:.2f}
            """
        )


        st.write(
            "📈 Respiratory Rate Variability"
        )


        st.write(
            f"""
            Standard deviation:
            {risk_explanation['respiratory_rate_variability']:.2f}
            """
        )


    # ========================================================
    # VITAL INTERPRETATION
    # ========================================================

    st.subheader(
        "🧠 Vital-Sign Interpretation"
    )


    for interpretation in risk_explanation[
        "vital_interpretations"
    ]:

        st.write(
            f"• {interpretation}"
        )


    # ========================================================
    # MODEL PROBABILITY EXPLANATION
    # ========================================================

    st.subheader(
        "🤖 Model Probability Explanation"
    )


    if probability >= threshold:

        st.warning(
            risk_explanation[
                "prediction_message"
            ]
        )

    else:

        st.info(
            risk_explanation[
                "prediction_message"
            ]
        )


    # ========================================================
    # OVERALL OBSERVATION SUMMARY
    # ========================================================

    st.subheader(
        "📌 Overall Observation Summary"
    )


    observation_summary = create_observation_summary(
        risk_explanation
    )


    summary_lines = observation_summary.split(
        "\n"
    )


    for line in summary_lines:

        if line.strip():

            clean_line = line.strip()

            clean_line = clean_line.lstrip(
                "-*• "
            )

            st.markdown(
                f"• {clean_line}"
            )


    st.caption(
        """
        ⚠️ This explanation summarizes the entered observations
        and model output. It does not establish that any individual
        vital sign caused the prediction and should not be used as
        a medical diagnosis or clinical decision.
        """
    )


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    st.header(
        "🧠 Model Information"
    )


    model_col1, model_col2, model_col3, model_col4 = (
        st.columns(4)
    )


    with model_col1:

        st.metric(
            "Model",
            "Random Forest"
        )


    with model_col2:

        st.metric(
            "Trees",
            "200"
        )


    with model_col3:

        st.metric(
            "ML Features",
            "25"
        )


    with model_col4:

        st.metric(
            "Threshold",
            "0.40"
        )


    st.info(
        """
        The deployed model is a Random Forest classifier with
        200 trees. It uses 25 engineered features generated from
        five ICU vital signs.

        Each vital sign contributes five statistical features:
        mean, minimum, maximum, standard deviation, and last value.
        """
    )


    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    st.header(
        "🔍 Feature Importance"
    )


    try:

        feature_importance_df = pd.read_csv(
            "feature_importance.csv"
        )


        feature_importance_df = (
            feature_importance_df
            .sort_values(
                "importance",
                ascending=False
            )
        )


        top_features = (
            feature_importance_df
            .head(10)
        )


        st.write(
            """
            Feature importance shows which engineered variables
            contributed most to the Random Forest's predictions
            across the dataset.
            """
        )


        importance_col1, importance_col2 = st.columns(2)


        with importance_col1:

            st.subheader(
                "📋 Top 10 Features"
            )


            display_importance = (
                top_features.copy()
            )


            display_importance[
                "importance"
            ] = (
                display_importance[
                    "importance"
                ]
                .round(4)
            )


            st.dataframe(
                display_importance,
                width="stretch"
            )


        with importance_col2:

            st.subheader(
                "📊 Importance Chart"
            )


            importance_fig = px.bar(
                top_features.sort_values(
                    "importance"
                ),
                x="importance",
                y="feature",
                orientation="h",
                title="Top 10 Random Forest Features"
            )


            importance_fig.update_layout(
                xaxis_title="Importance",
                yaxis_title="Feature"
            )


            st.plotly_chart(
                importance_fig,
                width="stretch"
            )


        st.info(
            """
            In this model, features such as SpO2 variability,
            respiratory-rate statistics, and heart-rate statistics
            appear among the most important features.

            Feature importance represents model-level contribution.
            It does not mean that a feature medically caused an outcome.
            """
        )


        st.caption(
            """
            Feature importance is an ML interpretation measure and
            should not be interpreted as medical causation.
            """
        )


    except Exception as e:

        st.warning(
            f"Feature importance information could not be loaded: {e}"
        )


    # ========================================================
    # MODEL PERFORMANCE
    # ========================================================

    st.header(
        "📊 Model Performance"
    )


    st.write(
        """
        The following metrics were calculated on the held-out
        evaluation set.
        """
    )


    accuracy_value = evaluation_metrics.get(
        "accuracy"
    )


    precision_value = evaluation_metrics.get(
        "precision"
    )


    recall_value = evaluation_metrics.get(
        "recall"
    )


    f1_value = evaluation_metrics.get(
        "f1"
    )


    roc_auc_value = evaluation_metrics.get(
        "roc_auc"
    )


    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = (
        st.columns(5)
    )


    with metric_col1:

        if accuracy_value is not None:

            st.metric(
                "Accuracy",
                f"{accuracy_value * 100:.2f}%"
            )

        else:

            st.metric(
                "Accuracy",
                "N/A"
            )


    with metric_col2:

        if precision_value is not None:

            st.metric(
                "Precision",
                f"{precision_value * 100:.2f}%"
            )

        else:

            st.metric(
                "Precision",
                "N/A"
            )


    with metric_col3:

        if recall_value is not None:

            st.metric(
                "Recall",
                f"{recall_value * 100:.2f}%"
            )

        else:

            st.metric(
                "Recall",
                "N/A"
            )


    with metric_col4:

        if f1_value is not None:

            st.metric(
                "F1 Score",
                f"{f1_value * 100:.2f}%"
            )

        else:

            st.metric(
                "F1 Score",
                "N/A"
            )


    with metric_col5:

        if roc_auc_value is not None:

            st.metric(
                "ROC-AUC",
                f"{roc_auc_value:.4f}"
            )

        else:

            st.metric(
                "ROC-AUC",
                "N/A"
            )


    # ========================================================
    # METRIC EXPLANATIONS
    # ========================================================

    st.subheader(
        "📚 Understanding the Metrics"
    )


    metric_explanation_col1, metric_explanation_col2 = (
        st.columns(2)
    )


    with metric_explanation_col1:

        st.write(
            """
            **Accuracy**

            Percentage of all test cases classified correctly.
            """
        )


        st.write(
            """
            **Precision**

            Among cases predicted as Expired, how many were actually
            Expired.
            """
        )


        st.write(
            """
            **Recall**

            Among actual Expired cases, how many were correctly
            identified by the model.
            """
        )


    with metric_explanation_col2:

        st.write(
            """
            **F1 Score**

            Harmonic mean of precision and recall. It is useful when
            the dataset contains imbalanced classes.
            """
        )


        st.write(
            """
            **ROC-AUC**

            Measures how well the model separates the two classes
            across different probability thresholds.
            """
        )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.subheader(
        "Confusion Matrix"
    )


    cm_df = pd.DataFrame(
        confusion_matrix_data,
        index=[
            "Actual Alive",
            "Actual Expired"
        ],
        columns=[
            "Predicted Alive",
            "Predicted Expired"
        ]
    )


    st.dataframe(
        cm_df,
        width="stretch"
    )


    cm_fig = px.imshow(
        cm_df,
        text_auto=True,
        title="Random Forest Confusion Matrix"
    )


    st.plotly_chart(
        cm_fig,
        width="stretch"
    )


    st.info(
        """
        The confusion matrix shows correct and incorrect predictions.

        • True Negative: Actual Alive predicted as Alive

        • False Positive: Actual Alive predicted as Expired

        • False Negative: Actual Expired predicted as Alive

        • True Positive: Actual Expired predicted as Expired
        """
    )


    # ========================================================
    # ROC CURVE
    # ========================================================

    st.subheader(
        "ROC Curve"
    )


    if (
        len(fpr_data) > 0
        and
        len(tpr_data) > 0
    ):

        roc_df = pd.DataFrame(
            {

                "False Positive Rate":
                    fpr_data,

                "True Positive Rate":
                    tpr_data
            }
        )


        roc_fig = px.line(
            roc_df,
            x="False Positive Rate",
            y="True Positive Rate",
            title="Random Forest ROC Curve"
        )


        roc_fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=1,
            y1=1,
            line_dash="dash"
        )


        st.plotly_chart(
            roc_fig,
            width="stretch"
        )


        st.info(
            f"""
            The Random Forest achieved a ROC-AUC of
            **{roc_auc_value:.4f}** on the evaluation set.

            A ROC-AUC of 0.5 represents random discrimination,
            while values closer to 1.0 indicate better separation
            between the two classes.
            """
        )


    else:

        st.info(
            "ROC curve data is not available."
        )


    # ========================================================
    # MODEL EVALUATION INFORMATION
    # ========================================================

    with st.expander(
        "ℹ️ How was the model evaluated?"
    ):

        if dataset_shape is not None:

            st.write(
                f"""
                The evaluation dataset contains
                **{dataset_shape[0]} records** and
                **{dataset_shape[1]} columns**.
                """
            )

        else:

            st.write(
                "The evaluation dataset contains 2323 records."
            )


        st.write(
            """
            **Evaluation process**

            • 25 engineered features were used.

            • The dataset was divided using an 80/20 train-test split.

            • Stratified splitting was used to preserve the target-class
              distribution.

            • Random Forest was trained using class balancing.

            • The selected prediction threshold was 0.40.
            """
        )


        st.write(
            f"""
            **Prediction threshold:** {evaluation_threshold:.2f}
            """
        )


        st.write(
            """
            The dataset is imbalanced, with more Alive cases than
            Expired cases. Therefore, accuracy was not used as the
            only criterion for model selection.
            """
        )


    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    st.header(
        "⚖️ Model Comparison"
    )


    st.write(
        """
        Logistic Regression and Random Forest were evaluated using
        the same dataset, the same stratified 80/20 train-test split,
        the same 25 features, class balancing, and the same 0.40
        prediction threshold.
        """
    )


    # --------------------------------------------------------
    # COMPARISON TABLE
    # --------------------------------------------------------

    comparison_table = pd.DataFrame(
        comparison_info[
            "comparison_table"
        ]
    )


    best_model = comparison_info[
        "best_model"
    ]


    st.success(
        f"🏆 Best model based on F1 Score: **{best_model}**"
    )


    st.subheader(
        "📋 Performance Comparison"
    )


    display_comparison = comparison_table.copy()


    for column in [

        "Accuracy",

        "Precision",

        "Recall",

        "F1 Score"
    ]:

        display_comparison[
            column
        ] = (
            display_comparison[
                column
            ]
            * 100
        ).round(2).astype(str) + "%"


    display_comparison[
        "ROC-AUC"
    ] = (
        display_comparison[
            "ROC-AUC"
        ]
        .round(4)
    )


    st.dataframe(
        display_comparison,
        width="stretch"
    )


    # ========================================================
    # MODEL COMPARISON CHART
    # ========================================================

    st.subheader(
        "📊 Compare Model Metrics"
    )


    selected_metric = st.selectbox(
        "Select a metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]
    )


    comparison_fig = px.bar(
        comparison_table,
        x="Model",
        y=selected_metric,
        text=selected_metric,
        title=f"{selected_metric} Comparison"
    )


    if selected_metric != "ROC-AUC":

        comparison_fig.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside"
        )

    else:

        comparison_fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside"
        )


    comparison_fig.update_layout(
        yaxis_title=selected_metric,
        xaxis_title="Model"
    )


    st.plotly_chart(
        comparison_fig,
        width="stretch"
    )


    # ========================================================
    # ALL METRICS COMPARISON
    # ========================================================

    st.subheader(
        "📈 Overall Model Comparison"
    )


    chart_df = comparison_table.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        var_name="Metric",
        value_name="Score"
    )


    overall_fig = px.bar(
        chart_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Logistic Regression vs Random Forest"
    )


    overall_fig.update_yaxes(
        range=[0, 1]
    )


    st.plotly_chart(
        overall_fig,
        width="stretch"
    )


    # ========================================================
    # WHY RANDOM FOREST?
    # ========================================================

    st.subheader(
        "💡 Why was Random Forest selected?"
    )


    rf_row = comparison_table[
        comparison_table["Model"]
        == "Random Forest"
    ].iloc[0]


    lr_row = comparison_table[
        comparison_table["Model"]
        == "Logistic Regression"
    ].iloc[0]


    st.write(
        f"""
        Random Forest was selected because it achieved the highest
        **F1 Score** in this model-comparison experiment.

        ### 🌳 Random Forest

        • Accuracy: {rf_row['Accuracy'] * 100:.2f}%

        • Precision: {rf_row['Precision'] * 100:.2f}%

        • Recall: {rf_row['Recall'] * 100:.2f}%

        • F1 Score: {rf_row['F1 Score'] * 100:.2f}%

        • ROC-AUC: {rf_row['ROC-AUC']:.4f}


        ### 📈 Logistic Regression

        • Accuracy: {lr_row['Accuracy'] * 100:.2f}%

        • Precision: {lr_row['Precision'] * 100:.2f}%

        • Recall: {lr_row['Recall'] * 100:.2f}%

        • F1 Score: {lr_row['F1 Score'] * 100:.2f}%

        • ROC-AUC: {lr_row['ROC-AUC']:.4f}
        """
    )


    st.info(
        """
        F1 Score was used as the main model-selection metric because
        the dataset is imbalanced.

        Random Forest achieved the higher F1 Score in this experiment,
        so it was selected as the final model.
        """
    )


    # ========================================================
    # FINAL PROJECT SUMMARY
    # ========================================================

    st.header(
        "📌 Project Summary"
    )


    summary_col1, summary_col2, summary_col3 = (
        st.columns(3)
    )


    with summary_col1:

        st.metric(
            "Input Vital Signs",
            "5"
        )


        st.write(
            """
            Heart Rate

            SpO2

            Respiratory Rate

            Systolic Blood Pressure

            Temperature
            """
        )


    with summary_col2:

        st.metric(
            "Engineered Features",
            "25"
        )


        st.write(
            """
            Mean

            Minimum

            Maximum

            Standard Deviation

            Last Value
            """
        )


    with summary_col3:

        st.metric(
            "Selected Model",
            "Random Forest"
        )


        st.write(
            """
            200 trees

            Class balancing enabled

            Threshold = 0.40
            """
        )


    st.success(
        """
        The complete pipeline connects ICU vital-sign input,
        feature engineering, FastAPI prediction, Random Forest
        classification, probability estimation, model explanation,
        and evaluation visualization in a single Streamlit application.
        """
    )


    # ========================================================
    # DOWNLOADABLE REPORT
    # ========================================================

    st.header(
        "📥 Prediction Report"
    )


    def create_prediction_report():

        report = []


        report.append(
            "ICU EARLY PATIENT DETERIORATION PREDICTION REPORT"
        )


        report.append(
            "=" * 60
        )


        report.append("")


        report.append(
            "1. ENTERED OBSERVATIONS"
        )


        report.append(
            "-" * 60
        )


        report.append(
            input_df.to_string(
                index=False
            )
        )


        report.append("")


        report.append(
            "2. VITAL-SIGN SUMMARY"
        )


        report.append(
            "-" * 60
        )


        report.append(
            f"Average Heart Rate: {avg_hr:.2f}"
        )


        report.append(
            f"Average SpO2: {avg_spo2:.2f}%"
        )


        report.append(
            f"Average Respiratory Rate: {avg_rr:.2f}"
        )


        report.append(
            f"Average Systolic Blood Pressure: {avg_bp:.2f}"
        )


        report.append(
            f"Average Temperature: {avg_temp:.2f} °C"
        )


        report.append(
            f"Minimum SpO2: {min_spo2:.2f}%"
        )


        report.append(
            f"Heart Rate Variability: {hr_variability:.2f}"
        )


        report.append(
            f"Respiratory Rate Variability: {rr_variability:.2f}"
        )


        report.append("")


        report.append(
            "3. PREDICTION RESULT"
        )


        report.append(
            "-" * 60
        )


        report.append(
            f"Prediction: {prediction_label}"
        )


        report.append(
            f"Probability of Eventual In-Hospital Mortality: "
            f"{probability * 100:.2f}%"
        )


        report.append(
            f"Prediction Threshold: {threshold:.2f}"
        )


        report.append(
            f"Risk Category: {risk_category}"
        )


        report.append("")


        report.append(
            "4. MODEL ASSESSMENT"
        )


        report.append(
            "-" * 60
        )


        report.append(
            f"Model Classification: {prediction_label}"
        )


        report.append(
            f"Probability: {probability * 100:.2f}%"
        )


        report.append(
            f"Threshold: {threshold * 100:.0f}%"
        )


        report.append("")


        report.append(
            "5. PATIENT RISK EXPLANATION"
        )


        report.append(
            "-" * 60
        )


        report.append(
            create_observation_summary(
                risk_explanation
            )
        )


        report.append("")


        report.append(
            "6. MODEL INFORMATION"
        )


        report.append(
            "-" * 60
        )


        report.append(
            "Model: Random Forest"
        )


        report.append(
            "Number of Trees: 200"
        )


        report.append(
            "Number of Features: 25"
        )


        report.append(
            "Target Mapping: 0 = Alive, 1 = Expired"
        )


        report.append(
            "Prediction Threshold: 0.40"
        )


        report.append("")


        report.append(
            "7. MODEL PERFORMANCE"
        )


        report.append(
            "-" * 60
        )


        if accuracy_value is not None:

            report.append(
                f"Accuracy: {accuracy_value * 100:.2f}%"
            )


        if precision_value is not None:

            report.append(
                f"Precision: {precision_value * 100:.2f}%"
            )


        if recall_value is not None:

            report.append(
                f"Recall: {recall_value * 100:.2f}%"
            )


        if f1_value is not None:

            report.append(
                f"F1 Score: {f1_value * 100:.2f}%"
            )


        if roc_auc_value is not None:

            report.append(
                f"ROC-AUC: {roc_auc_value:.4f}"
            )


        report.append("")


        report.append(
            "8. MODEL COMPARISON"
        )


        report.append(
            "-" * 60
        )


        report.append(
            display_comparison.to_string(
                index=False
            )
        )


        report.append("")


        report.append(
            "DISCLAIMER"
        )


        report.append(
            "-" * 60
        )


        report.append(
            "This is an educational/research prototype."
        )


        report.append(
            "It is not a medical diagnostic system."
        )


        report.append(
            "Predictions should not be used for real clinical decisions."
        )


        return "\n".join(
            report
        )


    report_text = create_prediction_report()


    st.download_button(
        label="📥 Download Prediction Report",
        data=report_text,
        file_name="icu_prediction_report.txt",
        mime="text/plain",
        width="stretch"
    )


# ============================================================
# END OF APPLICATION
# ============================================================