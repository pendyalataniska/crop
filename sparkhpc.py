import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from joblib import Parallel, delayed

# Load dataset
df = pd.read_csv("crop_yield_climate_dataset.csv")

# Target detect
target = [c for c in df.columns if "yield" in c.lower()][0]

X = df.drop(columns=[target])
y = df[target]

# Encode categorical
for col in X.select_dtypes(include='object').columns:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

# Fill missing
X = X.fillna(X.median(numeric_only=True))

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Function for parallel training
def train_and_predict(i):
    model = SVR()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return r2_score(y_test, pred), pred

# Run parallel
results = Parallel(n_jobs=-1)(delayed(train_and_predict)(i) for i in range(4))

# Separate scores & predictions
r2_scores = [r[0] for r in results]
predictions = [r[1] for r in results]

print("Parallel R2 scores:", r2_scores)
print("Best R2:", max(r2_scores))

# =========================
#  GRAPH 1: R2 Comparison
# =========================
plt.figure()
plt.bar(range(len(r2_scores)), r2_scores)
plt.title("Parallel R2 Scores")
plt.xlabel("Run")
plt.ylabel("R2 Score")
plt.show()

# =========================
#  GRAPH 2: Actual vs Predicted
# =========================
best_index = r2_scores.index(max(r2_scores))
best_pred = predictions[best_index]

plt.figure()
plt.scatter(y_test, best_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted (Best Model)")
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)])
plt.show()

# =========================
#  GRAPH 3: Error Distribution
# =========================
errors = y_test - best_pred

plt.figure()
plt.hist(errors, bins=20)
plt.title("Error Distribution")
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.show()