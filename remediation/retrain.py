import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "data/ai4i2020.csv"

def retrain_model():
    df = pd.read_csv(DATA_PATH)
    target = "Machine failure"
    X = df.drop(columns=["UDI", "Product ID", target])
    y = df[target]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=99
    )
    model.fit(X, y)

    joblib.dump(model, "models/primary_model.pkl")
    return "Retraining completed"
