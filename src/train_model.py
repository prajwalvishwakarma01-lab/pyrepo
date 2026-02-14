# src/train_model.py
"""
Train models for Student Performance Prediction.

Run from project root:
    python -m src.train_model
"""

import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# sklearn imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# local utils (make sure src/__init__.py exists)
from src.utils import load_data, preprocess

def main():
    # 1. Paths
    DATA_PATH = "data/student_performance.csv"
    MODEL_DIR = "models"
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 2. Load dataset
    df = load_data(DATA_PATH)
    print("✅ Dataset loaded successfully!")
    print(df.head())

    # 3. Preprocess to get features X and numeric target y
    X, y = preprocess(df)
    print("✅ Preprocessing done!")

    # Classification target (pass/fail) where pass = final_grade >= 50
    y_class = (y >= 50).astype(int)

    # 4. Train/test split (keep consistent random_state for reproducibility)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    # For classification target use the same split indices (split again for simplicity)
    _, _, ytrain_cls, ytest_cls = train_test_split(
        X, y_class, test_size=0.2, random_state=42)

    # 5. Regression: Random Forest to predict numeric final_grade
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)

    # Regression metrics
    mae = mean_absolute_error(y_test, preds)
    # Compute MSE first, then RMSE using numpy sqrt (works across sklearn versions)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    print("\n📊 Regression Results:")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    # 6. Classification: Logistic Regression to predict pass/fail
    lr = LogisticRegression(max_iter=200)
    lr.fit(X_train, ytrain_cls)
    pred_cls = lr.predict(X_test)

    print("\n🎯 Classification Results:")
    print("Accuracy:", accuracy_score(ytest_cls, pred_cls))
    print("Classification Report:\n", classification_report(ytest_cls, pred_cls))
    print("Confusion Matrix:\n", confusion_matrix(ytest_cls, pred_cls))

    # 7. Save models and (optional) encoders
    model_path = os.path.join(MODEL_DIR, "final_model.pkl")
    joblib.dump({'regressor': rf, 'classifier': lr}, model_path)
    print("✅ Saved models to", model_path)

    # 8. Feature importances (visual)
    try:
        importances = rf.feature_importances_
        feat_names = X.columns
        fi = pd.Series(importances, index=feat_names).sort_values(ascending=True)
        fi.plot(kind='barh', figsize=(8,5))
        plt.title("Feature Importances (Random Forest)")
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, "feature_importances.png"))
        plt.close()
        print("📈 Saved feature importances plot.")
    except Exception as e:
        print("⚠️ Could not save feature importances plot:", e)

if __name__ == "__main__":
    main()
