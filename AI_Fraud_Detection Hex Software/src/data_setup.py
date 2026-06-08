import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FRAUD_FILE = DATA_DIR / "fraud_data.csv"
TEST_FILE = DATA_DIR / "test_data.csv"

REQUIRED_COLUMNS = ["amount", "oldbalanceOrg", "newbalanceOrig", "is Fraud"]
SAMPLE_ROWS = [
    {"amount": 100.0, "oldbalanceOrg": 1000.0, "newbalanceOrig": 900.0, "is Fraud": 0},
    {"amount": 5000.0, "oldbalanceOrg": 10000.0, "newbalanceOrig": 5000.0, "is Fraud": 1},
    {"amount": 150.0, "oldbalanceOrg": 300.0, "newbalanceOrig": 150.0, "is Fraud": 0},
    {"amount": 2500.0, "oldbalanceOrg": 2500.0, "newbalanceOrig": 0.0, "is Fraud": 1},
    {"amount": 80.0, "oldbalanceOrg": 1200.0, "newbalanceOrig": 1120.0, "is Fraud": 0},
    {"amount": 3200.0, "oldbalanceOrg": 3200.0, "newbalanceOrig": 0.0, "is Fraud": 1},
    {"amount": 450.0, "oldbalanceOrg": 1000.0, "newbalanceOrig": 550.0, "is Fraud": 0},
    {"amount": 2200.0, "oldbalanceOrg": 2200.0, "newbalanceOrig": 0.0, "is Fraud": 1},
    {"amount": 600.0, "oldbalanceOrg": 2000.0, "newbalanceOrig": 1400.0, "is Fraud": 0},
    {"amount": 1800.0, "oldbalanceOrg": 1800.0, "newbalanceOrig": 0.0, "is Fraud": 1},
]

TEST_ROWS = [
    {"amount": 50.0, "oldbalanceOrg": 500.0, "newbalanceOrig": 450.0, "is Fraud": 0},
    {"amount": 2000.0, "oldbalanceOrg": 2000.0, "newbalanceOrig": 0.0, "is Fraud": 1},
    {"amount": 120.0, "oldbalanceOrg": 600.0, "newbalanceOrig": 480.0, "is Fraud": 0},
    {"amount": 2600.0, "oldbalanceOrg": 2600.0, "newbalanceOrig": 0.0, "is Fraud": 1},
]


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def check_file(path: Path) -> bool:
    return path.exists() and path.is_file()


def verify_columns(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader, None)
        if header is None:
            return False
        return all(column in header for column in REQUIRED_COLUMNS)


def create_sample_data() -> None:
    ensure_data_dir()
    if not check_file(FRAUD_FILE):
        write_csv(FRAUD_FILE, SAMPLE_ROWS)
        print(f"Created sample training file: {FRAUD_FILE}")
    else:
        print(f"Training file already exists: {FRAUD_FILE}")

    if not check_file(TEST_FILE):
        write_csv(TEST_FILE, TEST_ROWS)
        print(f"Created sample test file: {TEST_FILE}")
    else:
        print(f"Test file already exists: {TEST_FILE}")


def verify_data_files() -> None:
    ensure_data_dir()

    if not check_file(FRAUD_FILE):
        print(f"Missing file: {FRAUD_FILE}")
        print("Run this script to create a minimal sample dataset:")
        print("    python src/data_setup.py --create-sample")
        return

    if not verify_columns(FRAUD_FILE):
        print(f"File {FRAUD_FILE} does not contain the required columns.")
        print(f"Expected columns: {REQUIRED_COLUMNS}")
        return

    print(f"Verified training file: {FRAUD_FILE}")

    if check_file(TEST_FILE):
        if verify_columns(TEST_FILE):
            print(f"Verified test file: {TEST_FILE}")
        else:
            print(f"File {TEST_FILE} does not contain the required columns.")
            print(f"Expected columns: {REQUIRED_COLUMNS}")
    else:
        print(f"Optional test file missing: {TEST_FILE}")
        print("You can create it with --create-sample")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify fraud dataset CSV files and optionally create a minimal sample dataset."
    )
    parser.add_argument(
        "--create-sample",
        action="store_true",
        help="Create minimal sample fraud_data.csv and test_data.csv if they do not exist.",
    )
    args = parser.parse_args()

    if args.create_sample:
        create_sample_data()
    else:
        verify_data_files()


if __name__ == "__main__":
    main()
