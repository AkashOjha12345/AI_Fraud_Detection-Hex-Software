import pandas as pd
from typing import List, Tuple

DEFAULT_FEATURE_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "old_balance",
    "new_balance",
]
DEFAULT_TARGET_COLUMNS = [
    "is Fraud",
    "isFraud",
    "is_fraud",
    "fraud",
    "label",
]

def load_data(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    return data.dropna()


def find_target_column(data: pd.DataFrame) -> str:
    for column in DEFAULT_TARGET_COLUMNS:
        if column in data.columns:
            return column
    raise ValueError(
        "No supported target column found in the dataset. Supported columns: "
        + ", ".join(DEFAULT_TARGET_COLUMNS)
    )


def find_feature_columns(data: pd.DataFrame) -> List[str]:
    features = [column for column in DEFAULT_FEATURE_COLUMNS if column in data.columns]
    if len(features) < 3:
        raise ValueError(
            "No supported feature columns found. Expected at least 3 of: "
            + ", ".join(DEFAULT_FEATURE_COLUMNS)
        )
    return features[:3]


def prepare_training_data(
    data: pd.DataFrame,
    feature_columns: List[str] = None,
    target_column: str = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    data = clean_data(data)

    if target_column is None:
        target_column = find_target_column(data)
    if feature_columns is None:
        feature_columns = find_feature_columns(data)

    return data[feature_columns], data[target_column]
