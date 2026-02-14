# src/predict.py

import joblib
import pandas as pd
from src.utils import preprocess

def predict_single(input_data):
    """
    Predict final grade and pass/fail for one student.
    input_data: dictionary with all features.
    """

    # Load saved models
    models = joblib.load("models/final_model.pkl")
    reg = models['regressor']
    clf = models['classifier']

    # Create DataFrame for single row
    df = pd.DataFrame([input_data])
    X, _ = preprocess(df)

    # Predict
    grade = reg.predict(X)[0]
    status = clf.predict(X)[0]

    print("\n📘 Prediction Results:")
    print(f"Predicted Grade: {grade:.2f}")
    print("Predicted Status:", "Pass ✅" if status == 1 else "Fail ❌")

if __name__ == "__main__":
    sample = {
        'gender': 'F',
        'age': 17,
        'study_hours': 4.5,
        'attendance_pct': 90,
        'previous_grade': 78,
        'parental_education': 'Bachelor',
        'family_support': 'yes',
        'extracurricular': 'no',
        'health': 4,
        'absences': 2
    }

    predict_single(sample)
