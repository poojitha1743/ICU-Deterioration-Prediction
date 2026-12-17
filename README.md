# 🏥 ICU Patient Deterioration Prediction

A machine learning prototype that uses vital signs from the first 6 hours of an ICU stay to estimate the probability of in-hospital mortality. It includes a FastAPI backend and a Streamlit dashboard.

> **Disclaimer:** This is an educational project. It is not a medical device or diagnostic tool and must not be used for clinical decisions. The risk categories and reference ranges are not clinically validated.

##✨ Features

- Enter up to 20 timed observations and view vital-sign trends
- Input validation with range checks
- Mortality probability with a Low / Moderate / High demo risk category
- Plain-language summary of the entered vital signs
- Feature importance, confusion matrix, ROC curve and model comparison
- Downloadable text report

## ⚙️ How It Works

1. Keep observations from minute 0 to 360 of each ICU stay.
2. For each of 5 vital signs (heart rate, SpO2, respiratory rate, systolic blood pressure, temperature), compute mean, minimum, maximum, standard deviation and last value: 25 features.
3. Label each stay from `hospitaldischargestatus` (Alive = 0, Expired = 1).
4. Train a Random Forest (200 trees, balanced class weights).
5. Flag a stay as high risk when the probability is 0.40 or higher.

```
Streamlit (app.py) --> FastAPI (main.py) --> Random Forest (final_model.pkl)
```

##📂 Dataset

The files in `data/` follow the schema of the [eICU Collaborative Research Database Demo](https://physionet.org/content/eicu-crd-demo/) (de-identified ICU data).

| Item | Value |
| --- | --- |
| ICU stays used | 2,323 |
| Unique patients | 1,761 |
| Expired | 204 (8.8%) |
| Alive | 2,119 (91.2%) |

Citation: Johnson, A., Pollard, T., Badawi, O., & Raffa, J. (2021). eICU Collaborative Research Database Demo (version 2.0.1). PhysioNet. https://doi.org/10.13026/4mxk-na84

##📊 Results

Stratified 80/20 split (465 test stays), median imputation, threshold 0.40.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 55.7% | 13.0% | 70.7% | 0.220 | 0.640 |
| Random Forest | 90.1% | 40.7% | 26.8% | 0.324 | 0.729 |

Random Forest was chosen for its higher F1 score. Accuracy alone is misleading here: predicting "Alive" for every stay would score about 91%. The Random Forest identifies only about 1 in 4 of the deaths in the test set.

The most important features are SpO2 standard deviation, mean respiratory rate and minimum SpO2.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard |
| `main.py` | FastAPI prediction service |
| `risk_explanation.py` | Vital-sign explanations |
| `feature_engineering.py` | Builds `data/ml_dataset.csv` |
| `model_comparison.py` | Compares Logistic Regression and Random Forest |
| `model_evaluation.py` | Saves evaluation metrics and ROC data |
| `final_model.py` | Trains and saves the final model |
| `threshold_optimization.py` | Compares decision thresholds |
| `model_training.py`, `improved_model_training.py` | Earlier training experiments |
| `analysis.py`, `target_analysis.py` | Data exploration |

## Getting started

Requires Python 3.10 or later and scikit-learn 1.4 or later.

```bash
git clone https://github.com/poojitha1743/ICU-Deterioration-Prediction.git
cd ICU-Deterioration-Prediction
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn main:app --reload
```

In a second terminal, start the dashboard:

```bash
streamlit run app.py
```

The API docs are at http://127.0.0.1:8000/docs.

### Retrain the model (optional)

```bash
python feature_engineering.py
python model_comparison.py
python model_evaluation.py
python final_model.py
```

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Welcome message |
| GET | `/health` | Health check |
| GET | `/summary` | Dataset summary |
| POST | `/predict` | Prediction from the 25 features |

`/predict` takes fields named `<vital>_<statistic>`, for example `heart_rate_mean` or `spo2_min`. The vitals are `heart_rate`, `spo2`, `respiratory_rate`, `blood_pressure` and `temperature`. The statistics are `mean`, `min`, `max`, `std` and `last`.

The response contains `prediction`, `prediction_label`, `probability_of_expired` and `threshold`.

## Limitations

- Small, imbalanced demo dataset with no external validation.
- Blood pressure is missing for about 85% of stays and temperature for about 94%.
- The split is by ICU stay, so one patient can appear in both training and test data.
- The 0.40 threshold was compared on test data, so the results may be optimistic.
- The final model is trained on all data without the median imputer used during evaluation.
- The target is in-hospital mortality, which is only a proxy for "deterioration".

## Future improvements

- Split data by patient and tune the threshold on a validation set
- Use one preprocessing pipeline for training, evaluation and serving
- Improve recall and add probability calibration
- Pin dependency versions

## Author

**Sai Veera Poojitha Palla** · [GitHub](https://github.com/poojitha1743) 
⭐ If you find this project useful, don't forget to give it a star!
