from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Churn_Modelling.csv"
MODEL_DIR = ROOT / "models"

NUMBER_COLUMNS = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember",
]
CATEGORY_COLUMNS = ["Geography", "Gender"]
FEATURES = NUMBER_COLUMNS + CATEGORY_COLUMNS
SALARY_SCALE = 100_000


def load_data():
    data = pd.read_csv(DATA_PATH)
    return data[FEATURES + ["Exited", "EstimatedSalary"]]


def make_preprocessor():
    return ColumnTransformer([
        ("numbers", StandardScaler(), NUMBER_COLUMNS),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORY_COLUMNS),
    ])
