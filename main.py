from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="ICU Patient Deterioration Prediction API",
    description="API for predicting potential high-risk outcomes from ICU vital signs",
    version="1.0.0"
)


# --------------------------------------------------
# Load saved model and feature information
# --------------------------------------------------

MODEL_PATH = "final_model.pkl"
FEATURE_INFO_PATH = "feature_info.pkl"


try:
    model = joblib.load(MODEL_PATH)
    feature_info = joblib.load(FEATURE_INFO_PATH)

    FEATURE_COLUMNS = feature_info["feature_columns"]
    PREDICTION_THRESHOLD = feature_info["threshold"]

    print("Final model loaded successfully.")
    print("Number of features:", len(FEATURE_COLUMNS))
    print("Prediction threshold:", PREDICTION_THRESHOLD)

except Exception as error:

    model = None
    feature_info = None
    FEATURE_COLUMNS = []
    PREDICTION_THRESHOLD = 0.40

    print("Error loading model:", error)


# --------------------------------------------------
# Request model
# --------------------------------------------------

class PredictionRequest(BaseModel):

    heart_rate_mean: float | None = None
    heart_rate_min: float | None = None
    heart_rate_max: float | None = None
    heart_rate_std: float | None = None
    heart_rate_last: float | None = None

    spo2_mean: float | None = None
    spo2_min: float | None = None
    spo2_max: float | None = None
    spo2_std: float | None = None
    spo2_last: float | None = None

    respiratory_rate_mean: float | None = None
    respiratory_rate_min: float | None = None
    respiratory_rate_max: float | None = None
    respiratory_rate_std: float | None = None
    respiratory_rate_last: float | None = None

    blood_pressure_mean: float | None = None
    blood_pressure_min: float | None = None
    blood_pressure_max: float | None = None
    blood_pressure_std: float | None = None
    blood_pressure_last: float | None = None

    temperature_mean: float | None = None
    temperature_min: float | None = None
    temperature_max: float | None = None
    temperature_std: float | None = None
    temperature_last: float | None = None


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "ICU Patient Deterioration Prediction API is running"
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Dataset summary endpoint
# --------------------------------------------------

@app.get("/summary")
def get_summary():

    csv_file_path = "data/vitalPeriodic.csv"

    try:

        df = pd.read_csv(csv_file_path)

    except FileNotFoundError:

        return {
            "error": f"Dataset not found: {csv_file_path}"
        }

    except Exception as error:

        return {
            "error": f"Unable to load dataset: {str(error)}"
        }


    column_mapping = {

        "patientunitstayid": "patient_id",

        "observationoffset": "time",

        "heartrate": "heart_rate",

        "sao2": "spo2",

        "respiration": "respiratory_rate",

        "systemicsystolic": "blood_pressure",

        "temperature": "temperature"
    }


    existing_mapping = {

        old_name: new_name

        for old_name, new_name in column_mapping.items()

        if old_name in df.columns
    }


    df = df.rename(
        columns=existing_mapping
    )


    total_rows = len(df)

    total_columns = len(df.columns)


    if "patient_id" in df.columns:

        total_patients = int(
            df["patient_id"].nunique()
        )

    else:

        total_patients = 0


    vital_sign_columns = [

        "heart_rate",
        "spo2",
        "respiratory_rate",
        "blood_pressure",
        "temperature"
    ]


    available_vital_signs = [

        column

        for column in vital_sign_columns

        if column in df.columns
    ]


    if "time" in df.columns:

        time_values = pd.to_numeric(
            df["time"],
            errors="coerce"
        )

        time_range = {

            "min": float(
                time_values.min()
            ),

            "max": float(
                time_values.max()
            )
        }

    else:

        time_range = {

            "min": None,
            "max": None
        }


    return {

        "total_rows": total_rows,

        "total_columns": total_columns,

        "total_patients": total_patients,

        "available_vital_signs":
            available_vital_signs,

        "time_range":
            time_range
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    # Check whether model was loaded

    if model is None:

        return {

            "error":
                "Model could not be loaded."
        }


    # Convert request into dictionary

    input_data = request.model_dump()


    # Create DataFrame

    input_df = pd.DataFrame(
        [input_data]
    )


    # Make sure all required features exist

    for column in FEATURE_COLUMNS:

        if column not in input_df.columns:

            input_df[column] = np.nan


    # Arrange columns in exactly
    # the same order used during training

    input_df = input_df[
        FEATURE_COLUMNS
    ]


    # Get probability of Expired class

    probability = model.predict_proba(
        input_df
    )[0][1]


    # Apply selected threshold

    prediction = int(
        probability >= PREDICTION_THRESHOLD
    )


    # Convert prediction into readable label

    if prediction == 1:

        prediction_label = (
            "Potential high-risk outcome"
        )

    else:

        prediction_label = "Alive"


    return {

        "prediction": prediction,

        "prediction_label":
            prediction_label,

        "probability_of_expired":
            round(float(probability), 4),

        "threshold":
            PREDICTION_THRESHOLD
    }


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )