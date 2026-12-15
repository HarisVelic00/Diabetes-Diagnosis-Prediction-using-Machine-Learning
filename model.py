"""Data loading and model definitions shared by training, the app and the tests."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_PATH = Path(__file__).resolve().parent / "data" / "diabetes.xlsx"
SEED = 42
TARGET = "Diabetes"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigree", "Age"]
# A value of 0 is impossible for these, so it means "not measured"
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# Share of diabetic patients the screening threshold should catch
TARGET_RECALL = 0.80


def load_data(path=DATA_PATH):
    df = pd.read_excel(path)
    df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0, np.nan)
    return df[FEATURES], df[TARGET]


def split_data(X, y):
    """The one train/test split used everywhere: 80% / 20%, same share of cases in both."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def make_model(classifier=None):
    """Imputation and scaling are fitted on training data only."""
    if classifier is None:
        classifier = LogisticRegression()
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), classifier)


def candidate_models():
    return {
        "Logistic Regression": make_model(),
        "SVM": make_model(SVC()),
        "KNN": make_model(KNeighborsClassifier(n_neighbors=15)),
        "Random Forest": make_model(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED)),
    }


def screening_threshold(X, y, target_recall=TARGET_RECALL):
    """Highest probability cut-off that still catches `target_recall` of cases.

    Uses out-of-fold predictions, so the cut-off is not tuned on seen data.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    probabilities = cross_val_predict(make_model(), X, y, cv=cv,
                                      method="predict_proba")[:, 1]
    positives = np.sort(probabilities[np.asarray(y) == 1])
    return float(positives[int(np.floor((1 - target_recall) * len(positives)))])


def score_candidates(X_train, y_train, X_test):
    """Fit every candidate on the training data and score the test patients.

    Returns {model name: scores}. The scores are probabilities, except for the SVM,
    which has no probabilities of its own and returns its decision function.
    ROC and precision-recall curves only need the order of the scores, not their scale.
    """
    scores = {}
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        if hasattr(model, "predict_proba"):
            scores[name] = model.predict_proba(X_test)[:, 1]
        else:
            scores[name] = model.decision_function(X_test)
    return scores


def coefficients(model):
    """Standardised logistic regression coefficients, one per feature.

    Because every feature is scaled first, they can be compared with each other:
    a larger absolute value means a bigger effect on the log-odds per standard deviation.
    """
    return pd.Series(model[-1].coef_[0], index=FEATURES)


def contributions(model, patient):
    """How much each feature moves the log-odds compared with an average patient.

    Only valid for the logistic regression pipeline.
    """
    imputed_and_scaled = model[:-1].transform(patient[FEATURES])[0]
    return pd.Series(model[-1].coef_[0] * imputed_and_scaled, index=FEATURES)
