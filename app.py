"""Interactive diabetes risk simulator. Run with: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

from model import (coefficients, contributions, load_data, make_model, score_candidates,
                   screening_threshold, split_data)

LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose, 2 h after glucose drink (mg/dL)",
    "BloodPressure": "Diastolic blood pressure (mm Hg)",
    "SkinThickness": "Triceps skin fold (mm)",
    "Insulin": "Insulin, 2 h after glucose drink (µU/mL)",
    "BMI": "Body mass index",
    "DiabetesPedigree": "Family history score",
    "Age": "Age (years)",
}
# name: (min, max, default, step)
INPUTS = {
    "Pregnancies": (0, 17, 2, 1),
    "Glucose": (50, 200, 117, 1),
    "BloodPressure": (30, 122, 72, 1),
    "SkinThickness": (7, 99, 29, 1),
    "Insulin": (14, 846, 125, 1),
    "BMI": (18.0, 67.0, 32.0, 0.1),
    "DiabetesPedigree": (0.08, 2.42, 0.37, 0.01),
    "Age": (21, 81, 29, 1),
}
SHORT_LABELS = {
    "BloodPressure": "Blood pressure", "SkinThickness": "Skin fold",
    "BMI": "BMI", "DiabetesPedigree": "Family history", "Age": "Age",
}
OPTIONAL = {"SkinThickness", "Insulin", "DiabetesPedigree"}


@st.cache_resource
def train():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = make_model().fit(X_train, y_train)
    threshold = screening_threshold(X_train, y_train)
    scores = score_candidates(X_train, y_train, X_test)
    return model, threshold, X_test, y_test, scores


def curve_figure(display_class, y_test, scores, title, chance_line=False):
    """One plot with a curve per model.

    Built on a Figure object rather than pyplot, so nothing piles up in memory
    each time Streamlit reruns the script.
    """
    fig = Figure(figsize=(5, 4.2))
    ax = fig.subplots()
    for name, score in scores.items():
        display_class.from_predictions(y_test, score, ax=ax, name=name)
    if chance_line:
        # Drawn once here; asking each curve to draw it repeats it in the legend.
        ax.plot([0, 1], [0, 1], "k--", label="Chance level")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def read_patient():
    st.sidebar.header("Patient")
    values = {}
    for name, (low, high, default, step) in INPUTS.items():
        unknown = name in OPTIONAL and st.sidebar.checkbox(
            f"{LABELS[name]} not measured", value=name != "DiabetesPedigree")
        if unknown:
            values[name] = np.nan
        else:
            values[name] = st.sidebar.slider(LABELS[name], low, high, default, step)
    return pd.DataFrame([values], dtype=float)


def main():
    st.set_page_config(page_title="Diabetes risk simulator", page_icon="🩺")
    st.title("Diabetes risk simulator")
    st.warning("Educational demo, not a medical device. It was trained only on "
               "women aged 21+ of Pima heritage. For real concerns, see a doctor "
               "and get a blood test.")

    model, threshold, X_test, y_test, scores = train()
    patient = read_patient()
    risk = model.predict_proba(patient)[0, 1]

    patient_tab, screening_tab, quality_tab = st.tabs(
        ["This patient", "Screening simulation", "Model quality"])

    with patient_tab:
        st.metric("Estimated probability of diabetes", f"{risk:.0%}")
        st.progress(float(risk))
        if risk >= threshold:
            st.error(f"Above the {threshold:.0%} screening threshold: "
                     "follow-up testing would be suggested.")
        else:
            st.success(f"Below the {threshold:.0%} screening threshold.")

        st.subheader("What drives this estimate")
        effect = contributions(model, patient).rename(index=SHORT_LABELS)
        st.bar_chart(effect, horizontal=True)
        st.caption("Positive bars raise the estimate and negative bars lower it, "
                   "compared with an average patient. These are patterns in the "
                   "data, not causes.")

        st.subheader("What if one value changed?")
        name = st.selectbox("Value to vary", ["Glucose", "BMI", "Age"],
                            format_func=LABELS.get)
        low, high = INPUTS[name][:2]
        grid = pd.concat([patient] * 60, ignore_index=True)
        grid[name] = np.linspace(low, high, 60)
        curve = pd.DataFrame({LABELS[name]: grid[name],
                              "Probability": model.predict_proba(grid)[:, 1]})
        st.line_chart(curve, x=LABELS[name], y="Probability")

    with screening_tab:
        st.write(f"Screen {len(y_test)} patients the model never trained on, "
                 "and see what the threshold changes.")
        cut = st.slider("Refer for testing when probability is at least",
                        0.05, 0.95, round(threshold, 2), 0.01)
        flagged = model.predict_proba(X_test)[:, 1] >= cut
        sick = y_test.to_numpy() == 1
        left, middle, right = st.columns(3)
        left.metric("Cases caught", f"{(flagged & sick).sum()} of {sick.sum()}")
        middle.metric("Cases missed", int((~flagged & sick).sum()))
        right.metric("False alarms", f"{(flagged & ~sick).sum()} of {(~sick).sum()}")
        st.caption("A lower threshold misses fewer cases but sends more healthy "
                   "people for testing.")

    with quality_tab:
        st.write(f"All four models were trained on 80% of the data and tested on "
                 f"the same {len(y_test)} patients they had never seen.")
        auc = {name: roc_auc_score(y_test, score) for name, score in scores.items()}
        st.dataframe(pd.Series(auc, name="ROC AUC").round(3).to_frame())

        roc_col, pr_col = st.columns(2)
        roc_col.pyplot(curve_figure(RocCurveDisplay, y_test, scores, "ROC curve",
                                    chance_line=True))
        pr_col.pyplot(curve_figure(PrecisionRecallDisplay, y_test, scores,
                                   "Precision-recall curve"))
        st.caption("The closer a curve is to the top-left (ROC) or top-right "
                   "(precision-recall), the better. The four models are close, so "
                   "the simple, explainable logistic regression is used.")

        st.subheader("Which measurements matter most?")
        st.bar_chart(coefficients(model).rename(index=SHORT_LABELS)
                     .sort_values(key=abs), horizontal=True)
        st.caption("Logistic regression weight for each measurement after scaling, so "
                   "they can be compared. Glucose has the largest effect, then BMI.")


main()
