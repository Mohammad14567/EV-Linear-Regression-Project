"""
Electric Vehicle Battery Range Predictor
Model code: exploration -> preprocessing -> 70/30 split -> train -> test -> save

Dataset : EV Range Prediction - 2000 Dataset (Kaggle, rajamanigam)
File    : EV_Range_Prediction_Dataset_2000.csv
Target  : remaining_range (km)  ->  Linear Regression
Run     : python train_model.py
"""
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "EV_Range_Prediction_Dataset_2000.csv"
TARGET = "remaining_range"
NUMERIC = ["battery_soc", "battery_health", "speed", "power_consumption",
           "road_gradient", "temperature", "humidity", "wind_speed",
           "vehicle_load", "regen_braking"]
CATEGORICAL = ["traffic_density", "driving_style"]




                         #LOAD 
df = pd.read_csv(DATA_FILE)

           #EXPLORE
print("=" * 55); print("DATA EXPLORATION"); print("=" * 55)
print(f"Size: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Features used ({len(NUMERIC + CATEGORICAL)}): {NUMERIC + CATEGORICAL}")
print(f"Target: {TARGET} (km)")
print(f"Missing values in whole dataset: {df.isna().sum().sum()}")
print("\nTarget summary (km):\n" + df[TARGET].describe().round(1).to_string())
print("\nCorrelation with target:\n" +
      df[NUMERIC + [TARGET]].corr()[TARGET].drop(TARGET).sort_values().round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df[TARGET], bins=30, color="#2a9d8f", edgecolor="white")
ax[0].set_title("Distribution of remaining range"); ax[0].set_xlabel("Remaining range (km)"); ax[0].set_ylabel("Count")
ax[1].scatter(df["battery_soc"], df[TARGET], s=8, color="#264653", alpha=0.5)
ax[1].set_title("Battery level vs remaining range"); ax[1].set_xlabel("Battery SOC (%)"); ax[1].set_ylabel("Remaining range (km)")
plt.tight_layout(); plt.savefig("target_distribution.png", dpi=150); plt.close()

            # SPLIT 70 / 30
X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
print(f"\nTrain: {len(X_train)} rows (70%) | Test: {len(X_test)} rows (30%)")

                                  # PREPROCESSING + MODEL
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])
model = Pipeline([("preprocess", preprocess), ("regressor", LinearRegression())])

                           #  TRAIN
model.fit(X_train, y_train)

                             # TEST (once)
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
r2 = r2_score(y_test, pred)
print("\n" + "=" * 55); print("TEST RESULTS (30% test set)"); print("=" * 55)
print(f"MAE : {mae:.2f} km")
print(f"RMSE: {rmse:.2f} km")
print(f"R²  : {r2:.4f}")

plt.figure(figsize=(5.5, 5))
plt.scatter(y_test, pred, s=10, color="#e76f51", alpha=0.6)
lo, hi = y.min(), y.max()
plt.plot([lo, hi], [lo, hi], "k--", lw=1, label="Perfect prediction")
plt.xlabel("Actual remaining range (km)"); plt.ylabel("Predicted (km)")
plt.title(f"Actual vs Predicted (R² = {r2:.3f})"); plt.legend()
plt.tight_layout(); plt.savefig("actual_vs_predicted.png", dpi=150); plt.close()

                        # SAVE
joblib.dump(model, "ev_range_model.joblib")
json.dump({"mae": mae, "rmse": rmse, "r2": r2,
           "n_rows": len(df), "n_train": len(X_train), "n_test": len(X_test),
           "options": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}},
          open("model_info.json", "w"), indent=2)
print("\nSaved: ev_range_model.joblib, model_info.json, target_distribution.png, actual_vs_predicted.png")
