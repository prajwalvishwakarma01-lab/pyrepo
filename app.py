# app.py

import streamlit as st
import pandas as pd
import joblib
from src.utils import preprocess

# Load models
models = joblib.load("models/final_model.pkl")
reg = models['regressor']
clf = models['classifier']

st.title("🎓 Student Performance Predictor")
st.write("Enter student details below to predict final grade and pass/fail status.")

# Input form
with st.form("student_form"):
    gender = st.selectbox("Gender", ["M", "F"])
    age = st.slider("Age", 15, 20, 17)
    study_hours = st.slider("Daily Study Hours", 0.0, 6.0, 3.0)
    attendance_pct = st.slider("Attendance (%)", 50, 100, 85)
    previous_grade = st.slider("Previous Grade", 0, 100, 70)
    parental_education = st.selectbox("Parental Education", ["NoFormal", "HighSchool", "College", "Bachelor", "Master"])
    family_support = st.selectbox("Family Support", ["yes", "no"])
    extracurricular = st.selectbox("Extracurricular Activities", ["yes", "no"])
    health = st.slider("Health (1–5)", 1, 5, 4)
    absences = st.slider("Number of Absences", 0, 15, 3)

    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = {
        'gender': gender,
        'age': age,
        'study_hours': study_hours,
        'attendance_pct': attendance_pct,
        'previous_grade': previous_grade,
        'parental_education': parental_education,
        'family_support': family_support,
        'extracurricular': extracurricular,
        'health': health,
        'absences': absences
    }

    df = pd.DataFrame([input_data])
    X, _ = preprocess(df)

    grade = reg.predict(X)[0]
    status = clf.predict(X)[0]

    st.subheader("📘 Prediction Results")
    st.write(f"**Predicted Grade:** {grade:.2f}")
    st.write(f"**Predicted Status:** {'✅ Pass' if status == 1 else '❌ Fail'}")
    