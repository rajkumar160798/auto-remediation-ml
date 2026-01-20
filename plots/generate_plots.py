import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("data/ai4i2020.csv")

# Simulated drift metric
np.random.seed(42)
drift_score = np.linspace(0.02, 0.15, len(df))

plt.figure(figsize=(10,5))
plt.plot(drift_score, label="Drift Score")
plt.axhline(0.05, color="orange", linestyle="--", label="Retrain Threshold")
plt.axhline(0.01, color="red", linestyle="--", label="Fallback Threshold")
plt.legend()
plt.title("Drift Score Over Time")
plt.xlabel("Time")
plt.ylabel("Drift Metric")
plt.tight_layout()
plt.savefig("plots/drift_over_time.png")
plt.show()
