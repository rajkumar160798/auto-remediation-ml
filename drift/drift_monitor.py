import numpy as np
from scipy.stats import ks_2samp

class KSDriftDetector:
    def __init__(self, reference_data, p_val=0.05):
        self.reference_data = reference_data
        self.p_val = p_val

    def predict(self, new_data):
        p_values = []

        for i in range(self.reference_data.shape[1]):
            _, p = ks_2samp(
                self.reference_data[:, i],
                new_data[:, i]
            )
            p_values.append(p)

        min_p = float(np.min(p_values))

        return {
            "is_drift": int(min_p < self.p_val),
            "p_value": min_p
        }


def init_drift_detector(reference_data):
    return KSDriftDetector(reference_data)


def compute_drift(detector, new_data):
    return detector.predict(new_data)
