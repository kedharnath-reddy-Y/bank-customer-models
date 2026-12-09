import json

import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

from preprocess import FEATURES, MODEL_DIR, SALARY_SCALE

st.set_page_config(page_title="Bank Customer Models", layout="centered")


@st.cache_resource
def load_models():
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    churn = keras.models.load_model(MODEL_DIR / "churn.keras", compile=False)
    salary = keras.models.load_model(MODEL_DIR / "salary.keras", compile=False)
    return preprocessor, churn, salary


st.title("Bank Customer Models")

required = ["preprocessor.joblib", "churn.keras", "salary.keras", "metrics.json"]
for filename in required:
    if not (MODEL_DIR / filename).is_file():
        st.info("Run `python train.py` to create the models and test results.")
        st.stop()

preprocessor, churn, salary = load_models()
report = json.loads((MODEL_DIR / "metrics.json").read_text())
predict_tab, results_tab = st.tabs(["Predict", "Test results"])

with predict_tab:
    st.caption("Enter one customer profile to see both model estimates.")
    with st.form("customer"):
        left, right = st.columns(2)
        with left:
            geography = st.selectbox("Country", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.number_input("Age", 18, 92, 40)
            credit_score = st.number_input("Credit score", 350, 850, 650)
            balance = st.number_input("Account balance", min_value=0.0, value=50_000.0, step=1_000.0)
        with right:
            tenure = st.number_input("Years with the bank", 0, 10, 3)
            products = st.number_input("Bank products", 1, 4, 1)
            card = st.checkbox("Has a credit card", value=True)
            active = st.checkbox("Active member", value=True)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "CreditScore": credit_score,
            "Balance": balance,
            "Tenure": tenure,
            "NumOfProducts": products,
            "HasCrCard": int(card),
            "IsActiveMember": int(active),
        }])
        prepared = preprocessor.transform(customer[FEATURES])
        churn_score = churn.predict(prepared, verbose=0)[0][0]
        salary_estimate = salary.predict(prepared, verbose=0)[0][0] * SALARY_SCALE

        left, right = st.columns(2)
        left.metric("Churn score", f"{churn_score:.2f} / 1")
        left.caption("Likely to leave" if churn_score >= 0.5 else "Likely to stay")
        right.metric("Estimated salary", f"{salary_estimate:,.0f}")
        right.caption(f"Dataset units · test MAE {report['salary']['Neural network']:,.0f}")
        if report["salary"]["Neural network"] >= report["salary"]["Training median"]:
            st.caption("The median salary baseline was more accurate on the test set.")

with results_tab:
    st.caption(f"Both models were evaluated on {report['rows']['Test']:,} held-out customers.")
    st.subheader("Churn")
    st.bar_chart(pd.DataFrame(report["churn"]).T)
    st.caption("Higher ROC AUC and average precision are better.")
    customers = report["test_customers"]
    st.write(f"Test set: {customers['Stayed']:,} stayed and {customers['Left']:,} left.")

    st.subheader("Salary")
    salary_errors = pd.DataFrame.from_dict(report["salary"], orient="index", columns=["Mean absolute error"])
    st.bar_chart(salary_errors)
    st.caption("Lower mean absolute error is better. The baseline uses the training set's median salary.")
