import joblib

def activate_fallback():
    safe_model = joblib.load("models/safe_model.pkl")
    joblib.dump(safe_model, "models/primary_model.pkl")
    return "Fallback model activated"
