from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

from model import (FEATURES, ZERO_MEANS_MISSING, coefficients, contributions, load_data,
                   make_model, score_candidates, screening_threshold, split_data)

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture(scope="module")
def split():
    X, y = load_data()
    return split_data(X, y)


def test_data_is_complete_and_zeros_are_missing():
    X, y = load_data()
    assert list(X.columns) == FEATURES
    assert len(X) == 768 and set(y) == {0, 1}
    assert not (X[ZERO_MEANS_MISSING] == 0).any().any()


def test_split_keeps_the_share_of_cases(split):
    _, _, y_train, y_test = split
    assert len(y_test) == 154
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_model_beats_chance_by_a_clear_margin(split):
    X_train, X_test, y_train, y_test = split
    model = make_model().fit(X_train, y_train)
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) > 0.75


def test_higher_glucose_means_higher_risk(split):
    X_train, X_test, y_train, _ = split
    model = make_model().fit(X_train, y_train)
    patient = X_test.iloc[[0, 0]].copy()
    patient["Glucose"] = [90, 180]
    low, high = model.predict_proba(patient)[:, 1]
    assert high > low


def test_missing_values_are_accepted(split):
    X_train, X_test, y_train, _ = split
    model = make_model().fit(X_train, y_train)
    patient = X_test.iloc[[0]].copy()
    patient[["Insulin", "DiabetesPedigree"]] = np.nan
    assert 0 <= model.predict_proba(patient)[0, 1] <= 1
    assert contributions(model, patient).notna().all()


def test_screening_threshold_favours_recall(split):
    X_train, _, y_train, _ = split
    assert 0 < screening_threshold(X_train, y_train) < 0.5


def test_every_candidate_is_scored_on_the_test_patients(split):
    X_train, X_test, y_train, y_test = split
    scores = score_candidates(X_train, y_train, X_test)
    assert set(scores) == {"Logistic Regression", "SVM", "KNN", "Random Forest"}
    for score in scores.values():
        assert len(score) == len(y_test)
        assert roc_auc_score(y_test, score) > 0.75


def test_glucose_has_the_largest_coefficient(split):
    X_train, _, y_train, _ = split
    weights = coefficients(make_model().fit(X_train, y_train))
    assert weights.abs().idxmax() == "Glucose"


def test_app_runs_with_three_tabs():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 3
