from fastapi import FastAPI
import pandas as pd
import joblib

from drift.drift_monitor import init_drift_detector, compute_drift
from remediation.decision_engine import decide_action
from remediation.retrain import retrain_model
from remediation.fallback import activate_fallback

app = FastAPI()

df = pd.read_csv("data/ai4i2020.csv")

# Load encoder used during training
type_encoder = joblib.load("models/type_encoder.pkl")

# Apply same encoding BEFORE drift detector
df["Type"] = type_encoder.transform(df["Type"])

features = df.drop(columns=["UDI", "Product ID", "Machine failure"])

drift_detector = init_drift_detector(features.values.astype(float))


@app.get("/")
def health():
    return {"status": "ok", "service": "auto-remediation-ml"}


@app.post("/predict")
def predict(data: dict):
    model = joblib.load("models/primary_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    encoder = joblib.load("models/type_encoder.pkl")

    # Initialize input row
    X = pd.DataFrame(columns=feature_columns)
    X.loc[0] = 0

    for key, value in data.items():
        if key not in X.columns:
            raise ValueError(f"Unexpected feature: {key}")

        # Encode categorical feature
        if key == "Type":
            X.at[0, key] = encoder.transform([value])[0]
        else:
            X.at[0, key] = value

    prediction = int(model.predict(X)[0])


    drift_info = compute_drift(drift_detector,X.values.astype(float))
    action = decide_action(drift_info["p_value"])

    if action == "trigger_retraining":
        retrain_model()
    elif action == "fallback_to_slm":
        activate_fallback()

    return {
        "prediction": prediction,
        "drift_detected": bool(drift_info["is_drift"]),
        "p_value": float(drift_info["p_value"]),
        "action_taken": action
    }
