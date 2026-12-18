"""Tests for dataset inspection and leak-free preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from adsa.advisor import suggest_preprocessing_plan, suggest_problem_framing
from adsa.inspector import inspect_dataframe
from adsa.preprocessor import prepare_datasets
from adsa.samples import make_customer_churn_df, make_housing_prices_df
from adsa.state import InferredColumnKind, OutlierStrategy, TaskType


def test_inspector_detects_quality_issues_and_kinds():
    df = make_customer_churn_df(n_rows=200, seed=42)
    profile = inspect_dataframe(df, dataset_name="churn_test")

    assert profile.n_rows == len(df)
    assert profile.duplicate_rows == 6
    assert profile.suggested_target == "churn"
    assert profile.suggested_task == TaskType.CLASSIFICATION

    kind_by_col = {c.name: c.inferred_kind for c in profile.columns}
    assert kind_by_col["customer_id"] == InferredColumnKind.IDENTIFIER
    assert kind_by_col["region_code"] == InferredColumnKind.CONSTANT
    assert kind_by_col["monthly_charges"] == InferredColumnKind.NUMERIC
    assert kind_by_col["contract_type"] == InferredColumnKind.CATEGORICAL
    assert any("duplicate" in w.lower() for w in profile.warnings)


def test_inspector_regression_inference():
    df = make_housing_prices_df(n_rows=180, seed=7)
    profile = inspect_dataframe(df, dataset_name="housing_test")

    assert profile.suggested_target == "price_k"
    assert profile.suggested_task == TaskType.REGRESSION


def test_preprocessor_removes_duplicates_imputes_and_clips_without_nans():
    df = make_customer_churn_df(n_rows=240, seed=11)
    profile = inspect_dataframe(df, dataset_name="churn_prep")
    framing = suggest_problem_framing(profile)
    plan = suggest_preprocessing_plan(profile, framing)

    assert "customer_id" in plan.drop_columns
    assert "region_code" in plan.drop_columns
    assert plan.drop_duplicates is True
    assert plan.outlier_strategy == OutlierStrategy.IQR_CLIP

    prepared = prepare_datasets(df, framing, plan)
    assert prepared.cleaning_summary["dropped_duplicates"] >= 1
    assert not np.isnan(prepared.X_train_transformed).any()
    assert not np.isnan(prepared.X_test_transformed).any()
    assert prepared.X_train_transformed.shape[0] > prepared.X_test_transformed.shape[0]
    assert len(prepared.feature_names) == prepared.X_train_transformed.shape[1]
