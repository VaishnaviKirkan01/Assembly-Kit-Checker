
import json
import joblib
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "hybrid"
    / "assembly_hybrid_model.joblib"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "models"
    / "hybrid"
    / "hybrid_model_config.json"
)


class HybridService:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

        with open(CONFIG_PATH, "r") as file:
            self.config = json.load(file)

        self.features = self.config["features"]

    def predict(self, feature_data):

        input_data = pd.DataFrame(
            [feature_data],
            columns=self.features
        )

        prediction = int(self.model.predict(input_data)[0])

        probabilities = self.model.predict_proba(input_data)[0]

        return {
            "prediction": (
                "Logical Anomaly"
                if prediction == 1
                else "Normal"
            ),
            "normal_probability": round(
                float(probabilities[0]) * 100, 2
            ),
            "anomaly_probability": round(
                float(probabilities[1]) * 100, 2
            )
        }


hybrid_service = HybridService()
