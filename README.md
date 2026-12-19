# Diabetes Risk Simulator

An interactive app that estimates the probability of diabetes from clinical measurements, explains what drives each estimate and shows the trade-offs of screening.

> Educational project, **not a medical device**. Do not use it for diagnosis.

[![Tests](https://github.com/HarisVelic00/Diabetes-Diagnosis-Prediction-using-Machine-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/HarisVelic00/Diabetes-Diagnosis-Prediction-using-Machine-Learning/actions/workflows/tests.yml)

<table>
  <tr>
    <td align="center"><img src="images/app.png" width="100%" alt="App screenshot"><br><sub>The app</sub></td>
  </tr>
</table>

## Features

- **Patient simulator:** enter 8 measurements and get a probability. Values that were not measured can be left out.
- **Explanation:** see which values raise or lower the estimate.
- **What-if chart:** vary glucose, BMI or age and watch the probability change.
- **Screening simulation:** move the referral threshold and count cases caught, cases missed and false alarms.
- **Model quality tab:** ROC and precision-recall curves for all four models, plus which measurements matter most.

<table>
  <tr>
    <td align="center"><img src="images/quality.png" width="100%" alt="Model quality tab"><br><sub>Model quality tab</sub></td>
  </tr>
</table>

## Quick start

Requires Python 3.13 or newer. Tested on 3.13, 3.14 and 3.15 (see the Tests badge).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py             # the app
python train.py                  # model comparison and evaluation plots
```

Tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Data

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), originally from the US National Institute of Diabetes and Digestive and Kidney Diseases: 768 women aged 21 or older of Pima heritage, 268 with diabetes. It is stored with English column names in `data/diabetes.xlsx`.

A zero in glucose, blood pressure, skin fold, insulin or BMI means the value was not measured. These are treated as missing and filled with the median, using training data only.

## Model comparison

5-fold cross-validation, repeated 10 times, on the 80% training split:

| Model                   | Accuracy  | ROC AUC   | Brier score (lower is better) |
| ----------------------- | --------- | --------- | ----------------------------- |
| Baseline (always "no")  | 0.651     | 0.500     | 0.227                         |
| **Logistic Regression** | **0.783** | **0.840** | **0.153**                     |
| SVM                     | 0.766     | 0.831     | not computed                  |
| KNN                     | 0.764     | 0.830     | 0.158                         |
| Random Forest           | 0.763     | 0.835     | 0.156                         |

The models are close. Logistic Regression was chosen because it scores at least as well as the others, gives usable probabilities and is easy to explain.

## Test set results

154 patients not used for training. ROC AUC: 0.813.

| Threshold        | Accuracy | Recall (cases caught) | Precision |
| ---------------- | -------- | --------------------- | --------- |
| 0.50 (default)   | 0.708    | 0.500                 | 0.600     |
| 0.28 (screening) | 0.727    | 0.833                 | 0.577     |

The default threshold misses half of the diabetic patients. For screening, a missed case costs more than an extra blood test, so the threshold was chosen on the training data to catch about 80% of cases (83% on the test patients).

<table>
  <tr>
    <td align="center"><img src="images/results.png" width="100%" alt="Confusion matrix, ROC curve and calibration"><br><sub>Confusion matrix, ROC curve and calibration</sub></td>
  </tr>
</table>

## Terms used

- **ROC AUC:** chance that the model gives a higher probability to a random diabetic patient than to a random healthy one. 0.5 is guessing, 1.0 is perfect.
- **Recall:** share of real cases the model catches.
- **Precision:** share of flagged patients who really have diabetes.
- **Brier score:** average squared error of the predicted probabilities. Lower is better.
- **Threshold:** probability above which a patient is flagged for a blood test.

## Design decisions

- **Pipeline:** imputer, scaler and classifier are one scikit-learn `Pipeline`, so test data never influences the medians or scaling (no data leakage).
- **Stratified split:** the 80/20 split keeps the share of diabetic patients equal in both parts.
- **Repeated cross-validation:** a 154-patient test set is noisy, so models are compared with 5-fold cross-validation repeated 10 times.
- **Baseline:** a model that always answers "no" scores 65% accuracy, which puts the other numbers in context.
- **Requirements as lower bounds:** `>=` instead of exact pins, so new Python versions find prebuilt packages. CI tests the result.

## Project structure

```
├── app.py              # Streamlit app
├── model.py            # Data loading, pipeline, threshold, explanations
├── train.py            # Model comparison and evaluation
├── data/diabetes.xlsx
├── tests/
├── .github/workflows/  # runs the tests on Python 3.13, 3.14, 3.15
└── images/
```

## Limitations

- Small dataset from a single population, results do not transfer to men or other groups.
- Nearly half of the insulin values are missing.
- The data is old and has not been validated clinically.
