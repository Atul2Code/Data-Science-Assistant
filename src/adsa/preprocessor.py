"""Leak-free data cleaning, splitting, and scikit-learn preprocessing pipeline builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from .state import (
    CategoricalEncodingStrategy,
    CategoricalImputeStrategy,
    NumericImputeStrategy,
    OutlierStrategy,
    PreprocessingPlan,
    ProblemFraming,
    ScalingStrategy,
    TaskType,
)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to [Q1 - factor*IQR, Q3 + factor*IQR] learned strictly on train data."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X: np.ndarray, y: Any = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        iqr = q75 - q25
        # Where IQR is 0 (near-constant), avoid collapsing bounds unnecessarily
        safe_iqr = np.where(iqr > 0, iqr, 1e9)
        self.lower_bounds_ = np.where(iqr > 0, q25 - self.factor * safe_iqr, -np.inf)
        self.upper_bounds_ = np.where(iqr > 0, q75 + self.factor * safe_iqr, np.inf)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(len(self.lower_bounds_))], dtype=object)


@dataclass
class PreparedData:
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor_template: ColumnTransformer
    fitted_preprocessor: ColumnTransformer
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray
    feature_names: list[str]
    class_names: list[str] | None = None
    label_encoder: LabelEncoder | None = None
    cleaning_summary: dict[str, Any] = field(default_factory=dict)


def build_column_transformer(plan: PreprocessingPlan) -> ColumnTransformer:
    """Construct an unfitted sklearn ColumnTransformer matching the approved PreprocessingPlan."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if plan.numeric_columns:
        num_steps: list[tuple[str, Any]] = []
        if plan.numeric_impute != NumericImputeStrategy.NONE:
            num_steps.append(
                ("imputer", SimpleImputer(strategy=plan.numeric_impute.value))
            )
        if plan.outlier_strategy == OutlierStrategy.IQR_CLIP:
            num_steps.append(("outlier_clipper", IQRClipper(factor=1.5)))
        if plan.scaling == ScalingStrategy.STANDARD:
            num_steps.append(("scaler", StandardScaler()))
        elif plan.scaling == ScalingStrategy.ROBUST:
            num_steps.append(("scaler", RobustScaler()))
        elif plan.scaling == ScalingStrategy.MINMAX:
            num_steps.append(("scaler", MinMaxScaler()))

        if not num_steps:
            num_steps.append(("passthrough", "passthrough"))

        num_pipe = Pipeline(num_steps) if num_steps != [("passthrough", "passthrough")] else "passthrough"
        transformers.append(("num", num_pipe, list(plan.numeric_columns)))

    if plan.categorical_columns:
        cat_steps: list[tuple[str, Any]] = []
        if plan.categorical_impute == CategoricalImputeStrategy.MOST_FREQUENT:
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
        elif plan.categorical_impute == CategoricalImputeStrategy.CONSTANT_MISSING:
            cat_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value="missing")))

        if plan.categorical_encoding == CategoricalEncodingStrategy.ONEHOT:
            cat_steps.append(
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                )
            )
        else:
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                )
            )

        transformers.append(("cat", Pipeline(cat_steps), list(plan.categorical_columns)))

    if not transformers:
        raise ValueError("No numeric or categorical feature columns remain after drops.")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def _extract_feature_names(ct: ColumnTransformer, fallback_cols: list[str]) -> list[str]:
    try:
        names = ct.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        return list(fallback_cols)


def prepare_datasets(
    df: pd.DataFrame,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
) -> PreparedData:
    """Apply row-level cleaning, train/test split, and fit the approved preprocessor on train only."""
    target_col = framing.target_column
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    initial_rows = len(df)
    work_df = df.dropna(subset=[target_col]).copy()
    dropped_target_na = initial_rows - len(work_df)

    dropped_dups = 0
    if plan.drop_duplicates:
        before_dup = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        dropped_dups = before_dup - len(work_df)

    active_num = [c for c in plan.numeric_columns if c in work_df.columns and c != target_col and c not in plan.drop_columns]
    active_cat = [c for c in plan.categorical_columns if c in work_df.columns and c != target_col and c not in plan.drop_columns]

    if not active_num and not active_cat:
        raise ValueError("Preprocessing plan leaves 0 active feature columns.")

    # Coerce numeric columns cleanly and normalize categoricals to object/string for sklearn imputers
    X = work_df[active_num + active_cat].copy()
    for c in active_num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in active_cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

    y_raw = work_df[target_col]
    label_encoder: LabelEncoder | None = None
    class_names: list[str] | None = None

    if framing.task_type == TaskType.CLASSIFICATION:
        label_encoder = LabelEncoder()
        y_arr = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        # Stratify only when every class has >= 2 samples and test split can hold at least 1 per class
        counts = np.bincount(y_arr)
        can_stratify = len(counts) >= 2 and counts.min() >= 2 and int(len(y_arr) * plan.test_size) >= len(counts)
        stratify_arg = y_arr if can_stratify else None
    else:
        y_arr = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        valid_mask = ~np.isnan(y_arr)
        if not np.all(valid_mask):
            X = X.loc[valid_mask].reset_index(drop=True)
            y_arr = y_arr[valid_mask]
        stratify_arg = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_arr,
        test_size=plan.test_size,
        random_state=plan.random_state,
        stratify=stratify_arg,
    )

    resolved_plan = plan.model_copy(
        update={"numeric_columns": active_num, "categorical_columns": active_cat}
    )
    ct_template = build_column_transformer(resolved_plan)
    fitted_ct = build_column_transformer(resolved_plan)

    X_train_t = np.asarray(fitted_ct.fit_transform(X_train), dtype=np.float32)
    X_test_t = np.asarray(fitted_ct.transform(X_test), dtype=np.float32)
    feature_names = _extract_feature_names(fitted_ct, active_num + active_cat)

    summary = {
        "initial_rows": initial_rows,
        "dropped_target_na": dropped_target_na,
        "dropped_duplicates": dropped_dups,
        "clean_rows": len(X),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "raw_features": len(active_num) + len(active_cat),
        "transformed_features": int(X_train_t.shape[1]),
    }

    return PreparedData(
        X_train_raw=X_train,
        X_test_raw=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor_template=ct_template,
        fitted_preprocessor=fitted_ct,
        X_train_transformed=X_train_t,
        X_test_transformed=X_test_t,
        feature_names=feature_names,
        class_names=class_names,
        label_encoder=label_encoder,
        cleaning_summary=summary,
    )
