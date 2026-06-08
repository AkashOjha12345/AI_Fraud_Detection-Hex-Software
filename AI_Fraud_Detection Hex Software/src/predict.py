import pickle
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fraud_model.pkl"
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. Run src/train_model.py first."
    )

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

sample = np.array([[1000, 5000, 4000]])
prediction = model.predict(sample)
label = "Fraud Transaction" if int(prediction[0]) == 1 else "Normal Transaction"

print(f"Sample prediction: {label}")
