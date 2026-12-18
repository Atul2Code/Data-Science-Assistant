"""Built-in sample datasets for immediate testing and demonstration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes


SAMPLE_DESCRIPTIONS: dict[str, str] = {
    "customer_churn": (
        "Synthetic Telecom Churn (Classification, ~650 rows): mixed numeric & categorical "
        "features, missing values, skewed charges, outliers, an ID column, and a constant column."
    ),
    "housing_prices": (
        "Synthetic Housing Prices (Regression, ~650 rows): numeric & categorical neighborhood "
        "features, missing values, skewed lot sizes, outliers, and an ID column."
    ),
    "breast_cancer": (
        "UCI Breast Cancer Wisconsin (Binary Classification, 569 rows, 30 numeric features)."
    ),
    "diabetes": (
        "Scikit-learn Diabetes Progression (Regression, 442 rows, 10 numeric features)."
    ),
}


def make_customer_churn_df(n_rows: int = 650, seed: int = 42) -> pd.DataFrame:
    """Create a realistic messy classification dataset to showcase inspection & preprocessing."""
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{10000 + i}" for i in range(n_rows)]
    tenure_months = rng.integers(1, 72, size=n_rows).astype(float)
    monthly_charges = np.round(rng.lognormal(mean=4.1, sigma=0.35, size=n_rows), 2)
    # Inject a few realistic billing outliers
    outlier_idx = rng.choice(n_rows, size=8, replace=False)
    monthly_charges[outlier_idx] *= 3.8

    total_charges = np.round(tenure_months * monthly_charges + rng.normal(0, 40, n_rows), 2)
    total_charges = np.maximum(total_charges, 10.0)

    support_tickets = rng.poisson(lam=1.8, size=n_rows).astype(float)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.25, 0.20]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_rows,
        p=[0.38, 0.18, 0.22, 0.22],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"], size=n_rows, p=[0.48, 0.34, 0.18]
    )
    auto_pay = rng.choice(["Yes", "No"], size=n_rows, p=[0.45, 0.55])

    # Underlying churn probability from realistic domain signal
    logit = (
        -0.8
        - 0.032 * tenure_months
        + 0.012 * (monthly_charges - 65.0)
        + 0.32 * support_tickets
        + np.where(contract_type == "Month-to-month", 1.15, 0.0)
        + np.where(contract_type == "Two year", -0.85, 0.0)
        + np.where(internet_service == "Fiber optic", 0.45, 0.0)
        + np.where(auto_pay == "No", 0.35, -0.25)
        + rng.normal(0, 0.45, size=n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(prob >= 0.5, 1, 0)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "auto_pay": auto_pay,
            "region_code": "US-ALL",  # Constant column intentionally added
            "churn": churn,
        }
    )

    # Inject missing values into a few columns
    for col, frac in [("monthly_charges", 0.05), ("total_charges", 0.06), ("internet_service", 0.04)]:
        mask = rng.random(n_rows) < frac
        df.loc[mask, col] = np.nan

    # Add a few duplicate rows
    df = pd.concat([df, df.iloc[:6]], ignore_index=True)
    return df


def make_housing_prices_df(n_rows: int = 650, seed: int = 7) -> pd.DataFrame:
    """Create a realistic messy regression dataset for housing price prediction."""
    rng = np.random.default_rng(seed)

    listing_id = [f"HSE-{2000 + i}" for i in range(n_rows)]
    sqft = np.round(rng.lognormal(mean=7.45, sigma=0.35, size=n_rows), 0)
    bedrooms = rng.integers(1, 6, size=n_rows).astype(float)
    bathrooms = np.round(np.clip(bedrooms * 0.75 + rng.normal(0, 0.4, n_rows), 1.0, 5.0) * 2) / 2
    house_age = rng.integers(0, 85, size=n_rows).astype(float)
    lot_sqft = np.round(rng.lognormal(mean=8.6, sigma=0.55, size=n_rows), 0)
    # Outliers on lot size
    lot_sqft[rng.choice(n_rows, size=6, replace=False)] *= 4.5

    neighborhood = rng.choice(
        ["Downtown", "SuburbNorth", "SuburbSouth", "Waterfront", "RuralEdge"],
        size=n_rows,
        p=[0.22, 0.28, 0.24, 0.12, 0.14],
    )
    condition = rng.choice(["Fair", "Good", "Excellent"], size=n_rows, p=[0.2, 0.52, 0.28])

    neighborhood_bonus = np.select(
        [
            neighborhood == "Waterfront",
            neighborhood == "Downtown",
            neighborhood == "SuburbNorth",
            neighborhood == "SuburbSouth",
        ],
        [145.0, 85.0, 45.0, 25.0],
        default=-20.0,
    )
    condition_bonus = np.select(
        [condition == "Excellent", condition == "Good"],
        [55.0, 20.0],
        default=-15.0,
    )

    price_k = (
        95.0
        + 0.14 * sqft
        + 18.0 * bedrooms
        + 24.0 * bathrooms
        - 0.85 * house_age
        + 0.0025 * np.minimum(lot_sqft, 25000.0)
        + neighborhood_bonus
        + condition_bonus
        + rng.normal(0, 24.0, size=n_rows)
    )
    price_k = np.round(np.maximum(price_k, 60.0), 2)

    df = pd.DataFrame(
        {
            "listing_id": listing_id,
            "sqft": sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "house_age": house_age,
            "lot_sqft": lot_sqft,
            "neighborhood": neighborhood,
            "condition": condition,
            "price_k": price_k,
        }
    )

    for col, frac in [("house_age", 0.05), ("lot_sqft", 0.06), ("condition", 0.04)]:
        df.loc[rng.random(n_rows) < frac, col] = np.nan

    df = pd.concat([df, df.iloc[:4]], ignore_index=True)
    return df


def load_sample_dataset(name: str) -> tuple[pd.DataFrame, str]:
    """Load a built-in dataset by name and return (dataframe, default_target)."""
    key = name.strip().lower()
    if key == "customer_churn":
        return make_customer_churn_df(), "churn"
    if key == "housing_prices":
        return make_housing_prices_df(), "price_k"
    if key == "breast_cancer":
        ds = load_breast_cancer(as_frame=True)
        df = ds.frame.copy()
        return df, "target"
    if key == "diabetes":
        ds = load_diabetes(as_frame=True)
        df = ds.frame.copy()
        return df, "target"
    raise ValueError(
        f"Unknown sample dataset '{name}'. Available: {list(SAMPLE_DESCRIPTIONS.keys())}"
    )


def ensure_sample_csvs(data_dir: Path) -> dict[str, Path]:
    """Materialize the two realistic CSV datasets in data_dir for easy CLI/UI testing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    churn_path = data_dir / "customer_churn.csv"
    if not churn_path.exists():
        make_customer_churn_df().to_csv(churn_path, index=False)
    paths["customer_churn"] = churn_path

    housing_path = data_dir / "housing_prices.csv"
    if not housing_path.exists():
        make_housing_prices_df().to_csv(housing_path, index=False)
    paths["housing_prices"] = housing_path
    return paths
