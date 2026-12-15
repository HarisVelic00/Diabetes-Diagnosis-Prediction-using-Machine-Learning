"""Compare classifiers, evaluate the chosen one and save the plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from model import (SEED, candidate_models, load_data, make_model, screening_threshold,
                   split_data)

IMAGE_PATH = "images/results.png"


def compare(X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    metrics = {"accuracy": "accuracy", "roc_auc": "roc_auc", "brier": "neg_brier_score"}
    candidates = {"Baseline (always 'no')": DummyClassifier(), **candidate_models()}
    rows = {}
    for name, model in candidates.items():
        # SVC has no probabilities of its own, so it gets no Brier score
        scoring = {k: v for k, v in metrics.items() if not (name == "SVM" and k == "brier")}
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows[name] = {k: scores[f"test_{k}"].mean() for k in scoring}
    table = pd.DataFrame(rows).T
    table["brier"] = -table["brier"]
    return table


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Cross-validation on the training set (Brier: lower is better)")
    print(compare(X_train, y_train).round(3).to_string(), "\n")

    model = make_model().fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    threshold = screening_threshold(X_train, y_train)
    print(f"Test set ROC AUC: {roc_auc_score(y_test, probabilities):.3f}")
    for label, cut in [("default", 0.5), ("screening", threshold)]:
        print(f"\nLogistic Regression, {label} threshold {cut:.2f}")
        print(classification_report(y_test, probabilities >= cut, digits=3))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ConfusionMatrixDisplay.from_predictions(
        y_test, probabilities >= threshold, ax=axes[0], cmap="Blues",
        colorbar=False, display_labels=["No diabetes", "Diabetes"])
    axes[0].set_title(f"Screening threshold {threshold:.2f}")
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=axes[1],
                                     name="Logistic Regression", plot_chance_level=True)
    axes[1].set_title("ROC curve")
    # Equal-sized bins: with only 154 test patients, equal-width bins can hold very few
    CalibrationDisplay.from_predictions(y_test, probabilities, n_bins=6, ax=axes[2],
                                        strategy="quantile", name="Logistic Regression")
    axes[2].set_title("Calibration")
    fig.tight_layout()
    fig.savefig(IMAGE_PATH, dpi=140)


if __name__ == "__main__":
    main()
