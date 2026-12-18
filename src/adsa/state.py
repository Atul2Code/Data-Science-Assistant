"""State schemas and workflow models for the Autonomous Data Science Assistant."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class WorkflowStage(str, Enum):
    INIT = "init"
    AWAITING_PROBLEM_APPROVAL = "awaiting_problem_approval"
    AWAITING_PREPROCESSING_APPROVAL = "awaiting_preprocessing_approval"
    AWAITING_MODEL_APPROVAL = "awaiting_model_approval"
    AWAITING_REPORT_APPROVAL = "awaiting_report_approval"
    COMPLETED = "completed"
    ABORTED = "aborted"


class InferredColumnKind(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    TEXT = "text"
    CONSTANT = "constant"


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    inferred_kind: InferredColumnKind
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_pct: float
    sample_values: list[Any] = Field(default_factory=list)
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    skewness: float | None = None
    iqr_outlier_count: int = 0
    iqr_outlier_pct: float = 0.0
    top_categories: dict[str, int] = Field(default_factory=dict)


class DatasetProfile(BaseModel):
    dataset_name: str
    source_path: str | None = None
    n_rows: int
    n_cols: int
    duplicate_rows: int
    memory_mb: float
    columns: list[ColumnProfile]
    suggested_target: str | None = None
    suggested_task: TaskType = TaskType.CLASSIFICATION
    target_distribution: dict[str, Any] = Field(default_factory=dict)
    class_balance_ratio: float | None = None
    warnings: list[str] = Field(default_factory=list)
    llm_summary: str | None = None


class ProblemFraming(BaseModel):
    target_column: str
    task_type: TaskType
    ignored_columns: list[str] = Field(default_factory=list)
    primary_metric: str = "f1_weighted"
    rationale: str = ""


class NumericImputeStrategy(str, Enum):
    MEDIAN = "median"
    MEAN = "mean"
    NONE = "none"


class CategoricalImputeStrategy(str, Enum):
    MOST_FREQUENT = "most_frequent"
    CONSTANT_MISSING = "constant"
    NONE = "none"


class ScalingStrategy(str, Enum):
    STANDARD = "standard"
    ROBUST = "robust"
    MINMAX = "minmax"
    NONE = "none"


class CategoricalEncodingStrategy(str, Enum):
    ONEHOT = "onehot"
    ORDINAL = "ordinal"


class OutlierStrategy(str, Enum):
    NONE = "none"
    IQR_CLIP = "iqr_clip"


class PreprocessingPlan(BaseModel):
    drop_duplicates: bool = True
    drop_columns: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    numeric_impute: NumericImputeStrategy = NumericImputeStrategy.MEDIAN
    categorical_impute: CategoricalImputeStrategy = CategoricalImputeStrategy.MOST_FREQUENT
    outlier_strategy: OutlierStrategy = OutlierStrategy.NONE
    scaling: ScalingStrategy = ScalingStrategy.STANDARD
    categorical_encoding: CategoricalEncodingStrategy = CategoricalEncodingStrategy.ONEHOT
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = 42
    use_class_weight: bool = False
    rationale: list[str] = Field(default_factory=list)
    llm_notes: str | None = None


class ModelFamily(str, Enum):
    LOGISTIC_REGRESSION = "logistic_regression"
    RIDGE_REGRESSION = "ridge_regression"
    RANDOM_FOREST = "random_forest"
    HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"
    SVM = "svm"
    PYTORCH_MLP = "pytorch_mlp"


class ModelCandidateConfig(BaseModel):
    model_id: str
    display_name: str
    family: ModelFamily
    enabled: bool = True
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class EpochHistory(BaseModel):
    epoch: int
    train_loss: float
    val_loss: float | None = None
    val_score: float | None = None


class TrainingResult(BaseModel):
    model_id: str
    display_name: str
    family: ModelFamily
    task_type: TaskType
    train_time_sec: float
    cv_score_mean: float | None = None
    cv_score_std: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    primary_metric_name: str
    primary_metric_value: float
    confusion_matrix: list[list[int]] | None = None
    class_labels: list[str] | None = None
    y_test_sample: list[float] | None = None
    y_pred_sample: list[float] | None = None
    feature_importances: dict[str, float] = Field(default_factory=dict)
    epoch_history: list[EpochHistory] = Field(default_factory=list)
    artifact_path: str | None = None
    error: str | None = None


class ApprovalRecord(BaseModel):
    gate: str
    decision: Literal["approved", "modified", "rejected"]
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    reviewer_note: str = ""
    changes_summary: list[str] = Field(default_factory=list)


class RunArtifacts(BaseModel):
    run_id: str
    output_dir: str
    chosen_model_id: str
    chosen_model_name: str
    report_markdown_path: str
    report_html_path: str
    model_bundle_path: str | None = None
    chart_paths: dict[str, str] = Field(default_factory=dict)


class WorkflowSession(BaseModel):
    run_id: str
    stage: WorkflowStage = WorkflowStage.INIT
    dataset_profile: DatasetProfile | None = None
    problem_framing: ProblemFraming | None = None
    preprocessing_plan: PreprocessingPlan | None = None
    model_candidates: list[ModelCandidateConfig] = Field(default_factory=list)
    training_results: list[TrainingResult] = Field(default_factory=list)
    recommended_model_id: str | None = None
    selected_model_id: str | None = None
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    artifacts: RunArtifacts | None = None
    llm_report_narrative: str | None = None
