"""Preprocessing utilities and Scikit-learn pipeline transformers for CarbonWise."""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "CarbonEmission"

RAW_INPUT_COLUMNS = [
    "Body Type",
    "Sex",
    "Diet",
    "How Often Shower",
    "Heating Energy Source",
    "Transport",
    "Vehicle Type",
    "Social Activity",
    "Monthly Grocery Bill",
    "Frequency of Traveling by Air",
    "Vehicle Monthly Distance Km",
    "Waste Bag Size",
    "Waste Bag Weekly Count",
    "How Long TV PC Daily Hour",
    "How Many New Clothes Monthly",
    "How Long Internet Daily Hour",
    "Energy efficiency",
    "Recycling",
    "Cooking_With",
]

NUMERIC_COLUMNS = [
    "Monthly Grocery Bill",
    "Vehicle Monthly Distance Km",
    "Waste Bag Weekly Count",
    "How Long TV PC Daily Hour",
    "How Many New Clothes Monthly",
    "How Long Internet Daily Hour",
]

CATEGORICAL_COLUMNS = [
    "Body Type",
    "Sex",
    "Diet",
    "How Often Shower",
    "Heating Energy Source",
    "Transport",
    "Vehicle Type",
    "Social Activity",
    "Frequency of Traveling by Air",
    "Waste Bag Size",
    "Energy efficiency",
]

RECYCLING_ITEMS = ["Paper", "Plastic", "Glass", "Metal"]
COOKING_ITEMS = ["Stove", "Oven", "Microwave", "Grill", "Airfryer"]

BINARY_ENGINEERED_COLUMNS = [f"recycle_{item}" for item in RECYCLING_ITEMS] + [
    f"cook_{item}" for item in COOKING_ITEMS
]

VALID_CATEGORIES = {
    "Body Type": ["normal", "obese", "overweight", "underweight"],
    "Sex": ["female", "male"],
    "Diet": ["omnivore", "pescatarian", "vegan", "vegetarian"],
    "How Often Shower": ["daily", "less frequently", "more frequently", "twice a day"],
    "Heating Energy Source": ["coal", "electricity", "natural gas", "wood"],
    "Transport": ["private", "public", "walk/bicycle"],
    "Vehicle Type": ["diesel", "electric", "hybrid", "lpg", "petrol", "Not Applicable"],
    "Social Activity": ["never", "often", "sometimes"],
    "Frequency of Traveling by Air": ["frequently", "never", "rarely", "very frequently"],
    "Waste Bag Size": ["extra large", "large", "medium", "small"],
    "Energy efficiency": ["No", "Sometimes", "Yes"],
    "Recycling": RECYCLING_ITEMS,
    "Cooking_With": COOKING_ITEMS,
}


def safe_parse_list(value: Any) -> list[str]:
    """Safely parse list-style string values or Python iterables into a list of strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        text = value.strip()
        if not text or text == "[]":
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except (ValueError, SyntaxError):
            return [item.strip().strip("'\"") for item in text.strip("[]").split(",") if item.strip()]
    return []


class CarbonFeatureEngineer(BaseEstimator, TransformerMixin):
    """Handle structural missing Vehicle Type and expand list-style categorical features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CarbonFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_INPUT_COLUMNS)

        # Structural missingness: non-private transport records do not have a private vehicle type.
        vehicle_col = df["Vehicle Type"].astype(object)
        missing_mask = vehicle_col.isna() | (vehicle_col.astype(str).str.strip() == "") | (
            vehicle_col.astype(str).str.lower() == "nan"
        )
        non_private_mask = df["Transport"].astype(str).str.strip() != "private"
        df.loc[missing_mask | non_private_mask, "Vehicle Type"] = "Not Applicable"

        parsed_recycling = df["Recycling"].apply(safe_parse_list)
        for item in RECYCLING_ITEMS:
            df[f"recycle_{item}"] = parsed_recycling.apply(lambda items, target=item: int(target in items))

        parsed_cooking = df["Cooking_With"].apply(safe_parse_list)
        for item in COOKING_ITEMS:
            df[f"cook_{item}"] = parsed_cooking.apply(lambda items, target=item: int(target in items))

        df = df.drop(columns=["Recycling", "Cooking_With"])
        for col in NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        ordered_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + BINARY_ENGINEERED_COLUMNS
        return df[ordered_cols]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + BINARY_ENGINEERED_COLUMNS, dtype=object)


def build_preprocessor() -> Pipeline:
    """Create the complete leak-free preprocessing Pipeline."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLUMNS),
            ("cat", categorical_pipe, CATEGORICAL_COLUMNS),
            ("bin", binary_pipe, BINARY_ENGINEERED_COLUMNS),
        ],
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("engineer", CarbonFeatureEngineer()),
            ("columns", column_transformer),
        ]
    )
