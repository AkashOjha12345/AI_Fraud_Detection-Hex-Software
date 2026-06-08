import os
import pickle
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
sys.path.insert(0, str(CURRENT_DIR))

from data_preprocessing import load_data, prepare_training_data
from data_setup import create_sample_data

DATA_FILE = ROOT_DIR / "data" / "fraud_data.csv"
TEST_FILE = ROOT_DIR / "data" / "test_data.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_FILE = MODEL_DIR / "fraud_model.pkl"


def main():
    if not DATA_FILE.exists():
        print(
            f"Training data not found at {DATA_FILE}. Creating a minimal sample dataset."
        )
        create_sample_data()

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training data still missing after sample creation: {DATA_FILE}"
        )

    data = load_data(DATA_FILE)
    x, y = prepare_training_data(data)
    if y.ndim > 1:
        y = y.squeeze()

    stratify = y if y.nunique() > 1 else None
    x_train, x_test, y_train, y_test = x, x, y, y
    validation_on_same_data = False

    if stratify is not None:
        n_samples = len(y)
        n_classes = y.nunique()
        test_size = max(1, int(0.2 * n_samples))
        if test_size < n_classes:
            print(
                "Not enough samples to create a stratified validation split.",
                "Falling back to a non-stratified split.",
            )
            stratify = None

        try:
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=0.2,
                random_state=42,
                stratify=stratify,
            )
        except ValueError:
            print(
                "Stratified split failed. Retrying without stratification."
            )
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=0.2,
                random_state=42,
                stratify=None,
            )

        if stratify is None:
            validation_on_same_data = False

    model = RandomForestClassifier(random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_FILE, "wb") as model_file:
        pickle.dump(model, model_file)

    print(f"Model trained and saved to {MODEL_FILE}")

    y_pred = model.predict(x_test)
    if validation_on_same_data:
        print("Warning: validation used the same data as training.")
    print("Validation accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0))

    if TEST_FILE.exists():
        test_data = load_data(TEST_FILE)
        x_holdout, y_holdout = prepare_training_data(test_data)
        if y_holdout.ndim > 1:
            y_holdout = y_holdout.squeeze()
        y_holdout_pred = model.predict(x_holdout)
        print("\nHoldout evaluation on data/test_data.csv:")
        print("Holdout accuracy:", accuracy_score(y_holdout, y_holdout_pred))
        print(classification_report(y_holdout, y_holdout_pred, zero_division=0))
    else:
        print(f"No holdout test file found at {TEST_FILE}")


if __name__ == "__main__":
    main()
