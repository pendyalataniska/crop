import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE

# =========================
# CONFIG
# =========================
DATA_PATH = r"C:\Users\LAVAN KUMAR\Desktop\crop\crop_yield_climate_dataset.csv"
OUTPUT_DIR = "crop_yield_python_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates().reset_index(drop=True)

# =========================
# TARGET DETECTION (SAFE)
# =========================
target_col = None

for col in df.columns:
    if "yield" in col.lower():
        target_col = col
        break

if target_col is None:
    print("Available columns:", df.columns)
    raise ValueError("No yield-related column found")

print("Target column detected:", target_col)

X = df.drop(columns=[target_col])
y = df[target_col]

# =========================
# ENCODING
# =========================
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

X_encoded = X.copy()

for col in categorical_cols:
    X_encoded[col] = X_encoded[col].fillna(X_encoded[col].mode()[0])
    X_encoded[col] = LabelEncoder().fit_transform(X_encoded[col].astype(str))

for col in numeric_cols:
    X_encoded[col] = X_encoded[col].fillna(X_encoded[col].median())

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=RANDOM_STATE
)

# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled_all = scaler.fit_transform(X_encoded)

# =========================
# MODELS
# =========================
models = {

    "Support Vector Regression": SVR(kernel='rbf', C=100, gamma=0.1),

    "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=5),

    "XGBoost Regressor": XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
}

results = []
predictions = {}

# =========================
# TRAINING
# =========================
for name, model in models.items():
    print(f"Training: {name}")

    if "XGBoost" in name:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    results.append({
        "Model": name,
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae
    })

    predictions[name] = y_pred

results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
print("\nModel Results:\n", results_df)

# =========================
# CROSS VALIDATION
# =========================
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, model in models.items():
    if "XGBoost" in name:
        scores = cross_val_score(model, X_encoded, y, scoring="r2", cv=cv)
    else:
        scores = cross_val_score(model, X_scaled_all, y, scoring="r2", cv=cv)

    print(f"{name} CV R2:", scores.mean())

# =========================
# CLUSTERING
# =========================
clustering = DBSCAN(eps=2.5, min_samples=5)
clusters = clustering.fit_predict(X_scaled_all)

tsne = TSNE(n_components=2, random_state=RANDOM_STATE)
X_tsne = tsne.fit_transform(X_scaled_all)

plt.figure()
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=clusters)
plt.title("DBSCAN Clustering")
plt.savefig(os.path.join(OUTPUT_DIR, "cluster.png"))
plt.close()

print("Clustering done ✅")

# =========================
# VISUALS
# =========================

# R2
plt.figure(figsize=(8,5))
plt.bar(results_df["Model"], results_df["R2"])
plt.title("Model Comparison (R2 Score)")
plt.xticks(rotation=20)
plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"))
plt.show()

# RMSE
plt.figure(figsize=(8,5))
plt.bar(results_df["Model"], results_df["RMSE"])
plt.title("RMSE Comparison")
plt.xticks(rotation=20)
plt.savefig(os.path.join(OUTPUT_DIR, "rmse_comparison.png"))
plt.show()

# Actual vs Predicted
best_model_name = results_df.iloc[0]["Model"]
y_pred_best = predictions[best_model_name]

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_best)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title(f"Actual vs Predicted ({best_model_name})")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--')

plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"))
plt.show()

print("\nALL DONE SUCCESSFULLY 🎉")