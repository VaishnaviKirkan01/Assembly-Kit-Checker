
from backend.app.services.hybrid_service import hybrid_service
sample = {
    "anomaly_score": 41.161,
    "cereal_count": 1,
    "banana_chips_count": 3,
    "almonds_count": 0,
    "orange_count": 2,
    "apple_count": 1
}

result = hybrid_service.predict(sample)

print("HYBRID MODEL TEST")
print("=" * 35)
print("Prediction:", result["prediction"])
print("Normal Probability:", result["normal_probability"], "%")
print("Anomaly Probability:", result["anomaly_probability"], "%")
