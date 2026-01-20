import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Load data and artifacts
# -----------------------------
df = pd.read_csv("data/ai4i2020.csv")

encoder = joblib.load("models/type_encoder.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# Apply same encoding as training
df["Type"] = encoder.transform(df["Type"])

target = "Machine failure"
X = df[feature_columns]
y = df[target]

# -----------------------------
# Split timeline (simulate time)
# -----------------------------
split_1 = int(len(df) * 0.5)
split_2 = int(len(df) * 0.75)

X_train = X.iloc[:split_1]
y_train = y.iloc[:split_1]

X_clean = X.iloc[split_1:split_2]
y_clean = y.iloc[split_1:split_2]

X_drift = X.iloc[split_2:].copy()
y_drift = y.iloc[split_2:]

# -----------------------------
# Inject STRONG synthetic drift
# -----------------------------
np.random.seed(42)

X_drift["Air temperature [K]"] += np.random.normal(25, 5, size=len(X_drift))
X_drift["Process temperature [K]"] += np.random.normal(30, 6, size=len(X_drift))
X_drift["Torque [Nm]"] *= 1.35
X_drift["Rotational speed [rpm]"] *= 0.85
X_drift["Tool wear [min]"] += np.random.normal(40, 10, size=len(X_drift))

# -----------------------------
# Train BASELINE (production-like) model
# -----------------------------
baseline_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=6,
    min_samples_leaf=20,
    random_state=42
)

baseline_model.fit(X_train, y_train)

# -----------------------------
# Evaluation helper
# -----------------------------
def evaluate(model, X_eval, y_eval):
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1]

    return {
        "accuracy": accuracy_score(y_eval, y_pred),
        "recall": recall_score(y_eval, y_pred),       # failure recall
        "roc_auc": roc_auc_score(y_eval, y_prob)
    }

metrics_train = evaluate(baseline_model, X_train, y_train)
metrics_clean = evaluate(baseline_model, X_clean, y_clean)
metrics_drift = evaluate(baseline_model, X_drift, y_drift)

# -----------------------------
# Retrain model (remediation)
# -----------------------------
retrained_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=99
)

retrained_model.fit(
    pd.concat([X_train, X_drift]),
    pd.concat([y_train, y_drift])
)

metrics_recovered = evaluate(retrained_model, X_drift, y_drift)

# -----------------------------
# Plot Recall + ROC-AUC
# -----------------------------
stages = ["Training", "Clean", "Drifted", "Recovered"]

recall_values = [
    metrics_train["recall"],
    metrics_clean["recall"],
    metrics_drift["recall"],
    metrics_recovered["recall"]
]

auc_values = [
    metrics_train["roc_auc"],
    metrics_clean["roc_auc"],
    metrics_drift["roc_auc"],
    metrics_recovered["roc_auc"]
]

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(stages, recall_values, marker="o")
plt.title("Failure Recall Degradation and Recovery")
plt.ylabel("Recall (Failure Detection)")
plt.ylim(0, 1)
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(stages, auc_values, marker="o", color="orange")
plt.title("ROC-AUC Degradation and Recovery")
plt.ylabel("ROC-AUC")
plt.ylim(0.5, 1)
plt.grid(True)

plt.tight_layout()
plt.savefig("plots/remediation_recall_auc.png")
plt.show()

# -----------------------------
# Print summary
# -----------------------------
print("\nMetric Summary")
print("--------------")
for name, m in zip(
    stages,
    [metrics_train, metrics_clean, metrics_drift, metrics_recovered]
):
    print(
        f"{name:10s} | "
        f"Acc={m['accuracy']:.3f} | "
        f"Recall={m['recall']:.3f} | "
        f"AUC={m['roc_auc']:.3f}"
    )
