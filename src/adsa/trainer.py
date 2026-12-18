"""Candidate model factory, cross-validation, evaluation, and artifact persistence."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR

from .models import TabularMLPClassifier, TabularMLPRegressor
from .preprocessor import PreparedData
from .state import (
    EpochHistory,
    ModelCandidateConfig,
    ModelFamily,
    PreprocessingPlan,
    ProblemFraming,
    TaskType,
    TrainingResult,
)


def build_estimator(
    cfg: ModelCandidateConfig, task_type: TaskType, random_state: int = 42
) -> Any:
    """Instantiate an sklearn or PyTorch MLP estimator from ModelCandidateConfig."""
    hp = dict(cfg.hyperparams)

    if cfg.family == ModelFamily.LOGISTIC_REGRESSION:
        return LogisticRegression(
            C=float(hp.get("C", 1.0)),
            max_iter=int(hp.get("max_iter", 1000)),
            class_weight=hp.get("class_weight"),
            random_state=random_state,
        )

    if cfg.family == ModelFamily.RIDGE_REGRESSION:
        return Ridge(alpha=float(hp.get("alpha", 1.0)), random_state=random_state)

    if cfg.family == ModelFamily.RANDOM_FOREST:
        max_depth = hp.get("max_depth")
        if task_type == TaskType.CLASSIFICATION:
            return RandomForestClassifier(
                n_estimators=int(hp.get("n_estimators", 200)),
                max_depth=int(max_depth) if max_depth is not None else None,
                class_weight=hp.get("class_weight"),
                random_state=random_state,
                n_jobs=-1,
            )
        return RandomForestRegressor(
            n_estimators=int(hp.get("n_estimators", 200)),
            max_depth=int(max_depth) if max_depth is not None else None,
            random_state=random_state,
            n_jobs=-1,
        )

    if cfg.family == ModelFamily.HIST_GRADIENT_BOOSTING:
        max_depth = hp.get("max_depth")
        if task_type == TaskType.CLASSIFICATION:
            return HistGradientBoostingClassifier(
                max_iter=int(hp.get("max_iter", 150)),
                learning_rate=float(hp.get("learning_rate", 0.08)),
                max_depth=int(max_depth) if max_depth is not None else None,
                random_state=random_state,
            )
        return HistGradientBoostingRegressor(
            max_iter=int(hp.get("max_iter", 150)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            max_depth=int(max_depth) if max_depth is not None else None,
            random_state=random_state,
        )

    if cfg.family == ModelFamily.SVM:
        if task_type == TaskType.CLASSIFICATION:
            return SVC(
                C=float(hp.get("C", 1.5)),
                kernel=str(hp.get("kernel", "rbf")),
                class_weight=hp.get("class_weight"),
                probability=True,
                random_state=random_state,
            )
        return SVR(
            C=float(hp.get("C", 2.0)),
            epsilon=float(hp.get("epsilon", 0.1)),
            kernel=str(hp.get("kernel", "rbf")),
        )

    if cfg.family == ModelFamily.PYTORCH_MLP:
        common = {
            "hidden_dims": tuple(hp.get("hidden_dims", [128, 64])),
            "dropout": float(hp.get("dropout", 0.2)),
            "lr": float(hp.get("lr", 2e-3)),
            "epochs": int(hp.get("epochs", 50)),
            "batch_size": int(hp.get("batch_size", 32)),
            "weight_decay": float(hp.get("weight_decay", 1e-4)),
            "random_state": random_state,
        }
        if task_type == TaskType.CLASSIFICATION:
            return TabularMLPClassifier(**common)
        return TabularMLPRegressor(**common)

    raise ValueError(f"Unsupported model family: {cfg.family}")


def _compute_feature_importances(
    estimator: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    scoring: str,
    random_state: int,
) -> dict[str, float]:
    try:
        if hasattr(estimator, "feature_importances_"):
            raw = np.asarray(estimator.feature_importances_, dtype=float)
        elif hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float)
            raw = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            perm = permutation_importance(
                estimator,
                X_test,
                y_test,
                n_repeats=5,
                random_state=random_state,
                scoring=scoring,
            )
            raw = np.maximum(perm.importances_mean, 0.0)

        total = float(np.sum(raw))
        if total > 0:
            raw = raw / total
        pairs = sorted(
            zip(feature_names, raw.tolist()), key=lambda kv: abs(kv[1]), reverse=True
        )[:12]
        return {name: round(float(val), 4) for name, val in pairs}
    except Exception:
        return {}


def _safe_cv_splitter(
    y_train: np.ndarray, task_type: TaskType, requested_folds: int, random_state: int
):
    if task_type == TaskType.CLASSIFICATION:
        counts = np.bincount(y_train)
        min_class = int(counts.min()) if len(counts) else 0
        n_splits = max(2, min(requested_folds, min_class)) if min_class >= 2 else 0
        if n_splits >= 2:
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return None
    n_splits = max(2, min(requested_folds, len(y_train)))
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def train_and_evaluate_candidates(
    prepared: PreparedData,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
    candidates: list[ModelCandidateConfig],
    models_dir: Path | None = None,
    progress_callback: Any | None = None,
) -> list[TrainingResult]:
    """Train all enabled candidate models, cross-validate, evaluate on test set, and rank."""
    enabled = [c for c in candidates if c.enabled]
    if not enabled:
        raise ValueError("At least one candidate model must be enabled for training.")

    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)

    cv_splitter = _safe_cv_splitter(
        prepared.y_train, framing.task_type, plan.cv_folds, plan.random_state
    )
    cv_scoring = "f1_weighted" if framing.task_type == TaskType.CLASSIFICATION else "r2"
    primary_metric = framing.primary_metric

    results: list[TrainingResult] = []
    total = len(enabled)

    for idx, cfg in enumerate(enabled, start=1):
        if progress_callback:
            progress_callback(idx, total, cfg.display_name)

        t0 = time.perf_counter()
        try:
            estimator = build_estimator(cfg, framing.task_type, random_state=plan.random_state)

            cv_mean: float | None = None
            cv_std: float | None = None
            if cv_splitter is not None:
                # For PyTorch MLP on large tables, use 3 folds max to keep interactive UX fast
                cv_obj = cv_splitter
                if cfg.family == ModelFamily.PYTORCH_MLP and getattr(cv_splitter, "n_splits", 5) > 3:
                    cv_obj = (
                        StratifiedKFold(n_splits=3, shuffle=True, random_state=plan.random_state)
                        if framing.task_type == TaskType.CLASSIFICATION
                        else KFold(n_splits=3, shuffle=True, random_state=plan.random_state)
                    )
                cv_pipe = Pipeline(
                    [
                        ("preprocessor", clone(prepared.preprocessor_template)),
                        ("model", clone(estimator)),
                    ]
                )
                scores = cross_val_score(
                    cv_pipe,
                    prepared.X_train_raw,
                    prepared.y_train,
                    cv=cv_obj,
                    scoring=cv_scoring,
                )
                cv_mean = round(float(np.mean(scores)), 4)
                cv_std = round(float(np.std(scores)), 4)

            estimator.fit(prepared.X_train_transformed, prepared.y_train)
            y_pred = estimator.predict(prepared.X_test_transformed)
            elapsed = round(time.perf_counter() - t0, 3)

            metrics: dict[str, float] = {}
            cm_list: list[list[int]] | None = None
            y_test_sample: list[float] | None = None
            y_pred_sample: list[float] | None = None

            if framing.task_type == TaskType.CLASSIFICATION:
                acc = float(accuracy_score(prepared.y_test, y_pred))
                prec = float(precision_score(prepared.y_test, y_pred, average="weighted", zero_division=0))
                rec = float(recall_score(prepared.y_test, y_pred, average="weighted", zero_division=0))
                f1_w = float(f1_score(prepared.y_test, y_pred, average="weighted", zero_division=0))
                f1_m = float(f1_score(prepared.y_test, y_pred, average="macro", zero_division=0))
                metrics = {
                    "accuracy": round(acc, 4),
                    "precision_weighted": round(prec, 4),
                    "recall_weighted": round(rec, 4),
                    "f1_weighted": round(f1_w, 4),
                    "f1_macro": round(f1_m, 4),
                }

                if hasattr(estimator, "predict_proba"):
                    try:
                        proba = estimator.predict_proba(prepared.X_test_transformed)
                        n_classes = len(np.unique(prepared.y_test))
                        if n_classes == 2:
                            auc = roc_auc_score(prepared.y_test, proba[:, 1])
                            metrics["roc_auc"] = round(float(auc), 4)
                        elif n_classes > 2 and proba.shape[1] == n_classes:
                            auc = roc_auc_score(
                                prepared.y_test, proba, multi_class="ovr", average="weighted"
                            )
                            metrics["roc_auc"] = round(float(auc), 4)
                    except Exception:
                        pass

                cm = confusion_matrix(prepared.y_test, y_pred)
                cm_list = [[int(x) for x in row] for row in cm.tolist()]
            else:
                rmse = float(np.sqrt(mean_squared_error(prepared.y_test, y_pred)))
                mae = float(mean_absolute_error(prepared.y_test, y_pred))
                r2 = float(r2_score(prepared.y_test, y_pred))
                metrics = {
                    "r2": round(r2, 4),
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                }
                nonzero = np.abs(prepared.y_test) > 1e-6
                if np.any(nonzero):
                    mape = float(
                        np.mean(
                            np.abs((prepared.y_test[nonzero] - y_pred[nonzero]) / prepared.y_test[nonzero])
                        )
                        * 100.0
                    )
                    metrics["mape_pct"] = round(mape, 2)

                limit = min(200, len(prepared.y_test))
                y_test_sample = [round(float(v), 4) for v in prepared.y_test[:limit]]
                y_pred_sample = [round(float(v), 4) for v in y_pred[:limit]]

            importances = _compute_feature_importances(
                estimator,
                prepared.X_test_transformed,
                prepared.y_test,
                prepared.feature_names,
                scoring=cv_scoring,
                random_state=plan.random_state,
            )

            epoch_hist: list[EpochHistory] = []
            if hasattr(estimator, "history_"):
                for h in estimator.history_:
                    epoch_hist.append(
                        EpochHistory(
                            epoch=int(h["epoch"]),
                            train_loss=float(h["train_loss"]),
                            val_loss=float(h["val_loss"]) if "val_loss" in h else None,
                            val_score=float(h["val_score"]) if "val_score" in h else None,
                        )
                    )

            artifact_path: str | None = None
            if models_dir is not None:
                bundle = Pipeline(
                    [
                        ("preprocessor", prepared.fitted_preprocessor),
                        ("model", estimator),
                    ]
                )
                out_file = models_dir / f"{cfg.model_id}.joblib"
                joblib.dump(
                    {
                        "pipeline": bundle,
                        "label_encoder": prepared.label_encoder,
                        "feature_names": prepared.feature_names,
                        "target_column": framing.target_column,
                        "task_type": framing.task_type.value,
                    },
                    out_file,
                )
                artifact_path = str(out_file)

            p_val = metrics.get(primary_metric)
            if p_val is None:
                fallback_key = "f1_weighted" if framing.task_type == TaskType.CLASSIFICATION else "r2"
                p_val = metrics.get(fallback_key, 0.0)
                used_primary = fallback_key
            else:
                used_primary = primary_metric

            results.append(
                TrainingResult(
                    model_id=cfg.model_id,
                    display_name=cfg.display_name,
                    family=cfg.family,
                    task_type=framing.task_type,
                    train_time_sec=elapsed,
                    cv_score_mean=cv_mean,
                    cv_score_std=cv_std,
                    metrics=metrics,
                    primary_metric_name=used_primary,
                    primary_metric_value=float(p_val),
                    confusion_matrix=cm_list,
                    class_labels=prepared.class_names,
                    y_test_sample=y_test_sample,
                    y_pred_sample=y_pred_sample,
                    feature_importances=importances,
                    epoch_history=epoch_hist,
                    artifact_path=artifact_path,
                )
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            results.append(
                TrainingResult(
                    model_id=cfg.model_id,
                    display_name=cfg.display_name,
                    family=cfg.family,
                    task_type=framing.task_type,
                    train_time_sec=elapsed,
                    metrics={},
                    primary_metric_name=primary_metric,
                    primary_metric_value=float("-inf") if primary_metric not in {"rmse", "mae"} else float("inf"),
                    error=str(exc),
                )
            )

    lower_is_better = primary_metric in {"rmse", "mae", "mape_pct"}

    def _sort_key(r: TrainingResult) -> tuple[int, float]:
        if r.error:
            return (1, 0.0)
        val = r.primary_metric_value
        return (0, val if lower_is_better else -val)

    results.sort(key=_sort_key)
    return results
