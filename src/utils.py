# src/utils.py

import pandas as pd
import numpy as np

def load_data(path):
    """
    Loads CSV data from the given path and returns a DataFrame.
    """
    return pd.read_csv(path)

def preprocess(df):
    """
    Cleans and prepares data for training or prediction:
    - Fills missing values
    - Converts categories to numeric values
    - Separates features (X) and target (y) if available
    """

    # Fill missing numbers with median
    for c in ['study_hours','attendance_pct','previous_grade','health','absences','age']:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median())

    # Convert gender (M=0, F=1)
    if 'gender' in df.columns:
        df['gender'] = df['gender'].map({'M':0, 'F':1}).fillna(0)

    # Convert yes/no columns to 1/0
    for col in ['family_support','extracurricular']:
        if col in df.columns:
            df[col] = df[col].map({'yes':1,'no':0}).fillna(0)

    # Convert parental education levels to numbers
    edu_map = {'NoFormal':0, 'HighSchool':1, 'College':2, 'Bachelor':3, 'Master':4}
    if 'parental_education' in df.columns:
        df['parental_education'] = df['parental_education'].map(edu_map).fillna(0)

    # Features
    X = df[['gender','age','study_hours','attendance_pct','previous_grade',
            'parental_education','family_support','extracurricular','health','absences']]

    # Target (optional)
    y = df['final_grade'] if 'final_grade' in df.columns else None

    return X, y