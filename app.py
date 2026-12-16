import streamlit as st, joblib, json, pandas as pd

model = joblib.load("model.joblib")
info = json.load(open("results.json"))
t = info["threshold"]

st.title("Loan Default Risk Predictor")
st.caption("Gradient boosting model trained on 150k borrower records (Give Me Some Credit).")

c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    income = st.number_input("Monthly income", 0, 500000, 5000)
    dependents = st.number_input("Dependents", 0, 20, 0)
    open_lines = st.number_input("Open credit lines/loans", 0, 60, 8)
    real_estate = st.number_input("Real estate loans", 0, 30, 1)
with c2:
    util = st.slider("Revolving utilization", 0.0, 2.0, 0.3)
    debt_ratio = st.slider("Debt ratio", 0.0, 5.0, 0.4)
    late30 = st.number_input("Times 30-59 days late", 0, 20, 0)
    late60 = st.number_input("Times 60-89 days late", 0, 20, 0)
    late90 = st.number_input("Times 90+ days late", 0, 20, 0)

row = pd.DataFrame([{
    "RevolvingUtilizationOfUnsecuredLines": util, "age": age,
    "NumberOfTime30-59DaysPastDueNotWorse": late30, "DebtRatio": debt_ratio,
    "MonthlyIncome": income, "NumberOfOpenCreditLinesAndLoans": open_lines,
    "NumberOfTimes90DaysLate": late90, "NumberRealEstateLoansOrLines": real_estate,
    "NumberOfTime60-89DaysPastDueNotWorse": late60, "NumberOfDependents": dependents,
}])[info["features"]]

if st.button("Predict risk"):
    p = model.predict_proba(row)[0][1]
    band = "Low" if p < t / 2 else "Medium" if p < t else "High"
    st.metric("Risk score", f"{p:.1%}")
    st.subheader(f"Risk level: {band}")
    st.caption(f"'High' = above the cost-optimal cutoff of {t:.2f} "
               "(missed default assumed 5x costlier than a false alarm). "
               "Scores come from a class-weighted model, so treat them as relative risk, not exact probabilities.")

st.subheader("Features driving predictions")
st.bar_chart(pd.Series(info["importances"]).sort_values())

with st.expander("Model comparison (test set)"):
    st.table(pd.DataFrame(info["results"]))