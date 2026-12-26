"""Local teaching demo. Run with Streamlit or use python demo.py --evaluate."""
from pathlib import Path
import sys

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CSV = Path(__file__).resolve().with_name("heart (1).csv")
EXAMPLE = dict(age=50, sex=1, cp=2, trestbps=120, chol=200, fbs=0, restecg=1,
               thalach=150, exang=0, oldpeak=1.0, slope=1, ca=0, thal=2)
SEED = 42


def load_data():
    df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates()
    data = df[list(EXAMPLE) + ["target"]].apply(pd.to_numeric, errors="raise")
    if data.isna().any().any() or set(data.target) != {0, 1}:
        raise ValueError("Expected complete numerical records and a binary target.")
    return data.drop(columns="target"), data.target


def classifier():
    return RandomForestClassifier(n_estimators=100, random_state=SEED)


def evaluate():
    x, y = load_data()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for model in (DummyClassifier(strategy="most_frequent"), classifier()):
        pred = cross_val_predict(model, x, y, cv=folds)
        print(type(model).__name__, f"{int((pred == y).sum())}/{len(y)}",
              f"accuracy {accuracy_score(y, pred):.1%}")
        print("Rows = observed 0/1, columns = predicted 0/1")
        print(confusion_matrix(y, pred, labels=[0, 1]))


def render():
    import streamlit as st
    st.set_page_config(page_title="Heart disease | Model explorer", layout="centered")
    st.caption("MACHINE LEARNING   /   RANDOM FOREST")
    st.title("Heart disease model explorer")
    st.info("Use fictional values only. This teaching demo cannot diagnose disease or estimate individual medical risk.")
    if not CSV.is_file():
        st.error("Place the repository file heart (1).csv beside demo.py and reload.")
        st.stop()
    x, y = load_data()

    @st.cache_resource(show_spinner=False)
    def fit(features, labels):
        return classifier().fit(features, labels)

    model = fit(x, y)
    st.subheader("Change one input")
    st.write("Start with the fictional example below. Move a slider to compare the forest’s output with its starting value.")
    sample = EXAMPLE.copy()
    for key, name in (("thalach", "Maximum heart rate (bpm)"),
                      ("trestbps", "Resting blood pressure (mmHg)"),
                      ("age", "Age (years)")):
        sample[key] = st.slider(name, int(x[key].min()), int(x[key].max()), EXAMPLE[key])
    with st.expander("Other inputs and dataset codes"):
        st.caption("Categorical fields use the numeric codes in the CSV.")
        for key in ("sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"):
            values = sorted(x[key].unique().tolist())
            sample[key] = st.selectbox(key, values, index=values.index(EXAMPLE[key]))
        sample["chol"] = st.slider("Cholesterol (mg/dL)", int(x.chol.min()), int(x.chol.max()), EXAMPLE["chol"])
        sample["oldpeak"] = st.slider("ST depression (oldpeak)", float(x.oldpeak.min()), float(x.oldpeak.max()), EXAMPLE["oldpeak"], 0.1)

    rows = pd.DataFrame([EXAMPLE, sample], columns=x.columns)
    start, current = model.predict_proba(rows)[:, list(model.classes_).index(1)]
    st.subheader("Model response")
    left, right = st.columns(2)
    left.metric("Class 1 score", f"{current:.0%}", f"{100*(current-start):+.0f} percentage points", delta_color="off")
    right.metric("Predicted dataset label", str(model.predict(rows)[1]))
    st.caption(f"The starting class 1 score is {start:.0%}. The forest fits all {len(y)} unique rows for this interactive example. The evaluation command trains separate models for each fold.")
    st.caption("Changing an input shows how the model behaves. It does not establish cause and effect.")


if __name__ == "__main__":
    if "--evaluate" in sys.argv:
        evaluate()
    else:
        render()
