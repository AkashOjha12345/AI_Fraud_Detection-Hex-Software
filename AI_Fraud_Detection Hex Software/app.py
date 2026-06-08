from flask import Flask, render_template, request, abort
import pickle
import numpy as np
import sys
from pathlib import Path

app = Flask(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.pkl"

if not MODEL_PATH.exists():
    print(f"Model file not found at {MODEL_PATH}. Training a sample model now...")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    try:
        import train_model
    except Exception as exc:
        raise RuntimeError(
            "Unable to import train_model. Ensure src/train_model.py exists and dependencies are installed."
        ) from exc

    try:
        train_model.main()
    except Exception as exc:
        raise RuntimeError(
            "Model training failed inside app startup. Run src/train_model.py manually to inspect the error."
        ) from exc

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file still missing at {MODEL_PATH} after training."
        )

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        amount = float(request.form["amount"])
        oldbalance = float(request.form["oldbalanceOrg"])
        newbalance = float(request.form["newbalanceOrig"])
    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error_message="Please enter valid numeric values for all fields.",
        )

    features = np.array([[amount, oldbalance, newbalance]])
    prediction = model.predict(features)
    result = "Fraud Transaction" if int(prediction[0]) == 1 else "Normal Transaction"

    return render_template("result.html", prediction=result)

@app.route("/report")
def report():
    report_dir = Path(__file__).resolve().parent / "reports"
    reports = []
    if report_dir.exists() and report_dir.is_dir():
        reports = sorted([p.name for p in report_dir.iterdir() if p.is_file()])
    return render_template("report.html", reports=reports)

@app.route("/report/<path:filename>")
def report_file(filename):
    report_dir = Path(__file__).resolve().parent / "reports"
    requested_file = (report_dir / filename).resolve()
    if not requested_file.exists() or not requested_file.is_file() or requested_file.parent != report_dir.resolve():
        abort(404)

    content = requested_file.read_text(encoding="utf-8", errors="replace")
    return render_template(
        "report_view.html",
        filename=filename,
        content=content,
    )

if __name__ == "__main__":
    app.run(debug=True)
