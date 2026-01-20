import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "data/ai4i2020.csv"

df = pd.read_csv(DATA_PATH)

# Encode categorical feature
encoder = LabelEncoder()
df["Type"] = encoder.fit_transform(df["Type"])

target = "Machine failure"
features = df.drop(columns=["UDI", "Product ID", target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    features, y, test_size=0.2, random_state=42
)

# Save schema artifacts
feature_columns = X_train.columns.tolist()
joblib.dump(feature_columns, "models/feature_columns.pkl")
joblib.dump(encoder, "models/type_encoder.pkl")

# Primary model
primary_model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
primary_model.fit(X_train, y_train)

# Safe fallback model
safe_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=5,
    random_state=42
)
safe_model.fit(X_train, y_train)

print("Primary accuracy:", accuracy_score(y_test, primary_model.predict(X_test)))
print("Safe accuracy:", accuracy_score(y_test, safe_model.predict(X_test)))

joblib.dump(primary_model, "models/primary_model.pkl")
joblib.dump(safe_model, "models/safe_model.pkl")
