"""Autonomous rule-based advisor with optional LLM narrative enrichment."""

from __future__ import annotations

from .llm import LLMConfig, generate_llm_text
from .state import (
    CategoricalEncodingStrategy,
    CategoricalImputeStrategy,
    DatasetProfile,
    InferredColumnKind,
    ModelCandidateConfig,
    ModelFamily,
    NumericImputeStrategy,
    OutlierStrategy,
    PreprocessingPlan,
    ProblemFraming,
    ScalingStrategy,
    TaskType,
    TrainingResult,
)


def suggest_problem_framing(
    profile: DatasetProfile,
    target_override: str | None = None,
    task_override: TaskType | None = None,
) -> ProblemFraming:
    """Suggest target column, task type, ignored columns, and primary evaluation metric."""
    target = target_override or profile.suggested_target or profile.columns[-1].name
    task = task_override or profile.suggested_task

    ignored = [
        col.name
        for col in profile.columns
        if col.name != target
        and col.inferred_kind
        in {
            InferredColumnKind.IDENTIFIER,
            InferredColumnKind.CONSTANT,
            InferredColumnKind.DATETIME,
            InferredColumnKind.TEXT,
        }
    ]

    if task == TaskType.CLASSIFICATION:
        primary_metric = "f1_weighted"
        rationale = (
            f"Target '{target}' is framed as classification. Using 'f1_weighted' as primary metric "
            "to balance precision and recall across classes."
        )
    else:
        primary_metric = "r2"
        rationale = (
            f"Target '{target}' is framed as continuous regression. Using 'r2' (with RMSE/MAE "
            "reported alongside) as primary ranking metric."
        )

    if ignored:
        rationale += f" Recommended ignoring non-predictive/unsupported columns: {ignored}."

    return ProblemFraming(
        target_column=target,
        task_type=task,
        ignored_columns=ignored,
        primary_metric=primary_metric,
        rationale=rationale,
    )


def suggest_preprocessing_plan(
    profile: DatasetProfile,
    framing: ProblemFraming,
    llm_config: LLMConfig | None = None,
) -> PreprocessingPlan:
    """Analyze DatasetProfile and ProblemFraming to propose a leak-free preprocessing plan."""
    rationale: list[str] = []
    drop_cols = list(dict.fromkeys(framing.ignored_columns))

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    has_skew_or_outliers = False
    has_numeric_missing = False
    has_categorical_missing = False
    max_cat_cardinality = 0

    for col in profile.columns:
        if col.name == framing.target_column or col.name in drop_cols:
            continue

        if col.missing_pct >= 60.0:
            drop_cols.append(col.name)
            rationale.append(f"Drop '{col.name}' due to excessive missingness ({col.missing_pct:.1f}%).")
            continue

        if col.inferred_kind == InferredColumnKind.NUMERIC:
            numeric_cols.append(col.name)
            if col.missing_count > 0:
                has_numeric_missing = True
            if col.iqr_outlier_pct >= 1.5 or (col.skewness is not None and abs(col.skewness) >= 1.5):
                has_skew_or_outliers = True
        elif col.inferred_kind in {InferredColumnKind.CATEGORICAL, InferredColumnKind.BOOLEAN}:
            categorical_cols.append(col.name)
            max_cat_cardinality = max(max_cat_cardinality, col.unique_count)
            if col.missing_count > 0:
                has_categorical_missing = True
        else:
            drop_cols.append(col.name)
            rationale.append(f"Drop '{col.name}' (inferred kind={col.inferred_kind.value}).")

    drop_duplicates = profile.duplicate_rows > 0
    if drop_duplicates:
        rationale.append(f"Remove {profile.duplicate_rows} exact duplicate rows before splitting.")

    num_impute = NumericImputeStrategy.MEDIAN
    if has_numeric_missing:
        rationale.append("Impute missing numeric features with median (robust to skewed distributions).")

    cat_impute = CategoricalImputeStrategy.MOST_FREQUENT
    if has_categorical_missing:
        rationale.append("Impute missing categorical features with most frequent category.")

    outlier_strategy = OutlierStrategy.IQR_CLIP if has_skew_or_outliers else OutlierStrategy.NONE
    scaling = ScalingStrategy.ROBUST if has_skew_or_outliers else ScalingStrategy.STANDARD
    if has_skew_or_outliers:
        rationale.append(
            "Detected skewness or IQR outliers: recommend IQR clipping and RobustScaler for linear/SVM/MLP stability."
        )
    else:
        rationale.append("Recommend StandardScaler on numeric features for linear, SVM, and neural network models.")

    encoding = (
        CategoricalEncodingStrategy.ORDINAL
        if max_cat_cardinality > 25
        else CategoricalEncodingStrategy.ONEHOT
    )
    if categorical_cols:
        rationale.append(
            f"Encode {len(categorical_cols)} categorical column(s) using {encoding.value} encoding."
        )

    use_class_weight = (
        framing.task_type == TaskType.CLASSIFICATION
        and profile.class_balance_ratio is not None
        and profile.class_balance_ratio < 0.5
    )
    if use_class_weight:
        rationale.append(
            f"Class imbalance ratio is {profile.class_balance_ratio:.2f}: enable balanced class weights where supported."
        )

    cv_folds = 3 if profile.n_rows < 200 else 5
    test_size = 0.25 if profile.n_rows < 250 else 0.2

    plan = PreprocessingPlan(
        drop_duplicates=drop_duplicates,
        drop_columns=drop_cols,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        numeric_impute=num_impute,
        categorical_impute=cat_impute,
        outlier_strategy=outlier_strategy,
        scaling=scaling,
        categorical_encoding=encoding,
        test_size=test_size,
        cv_folds=cv_folds,
        random_state=42,
        use_class_weight=use_class_weight,
        rationale=rationale,
    )

    if llm_config and llm_config.is_enabled:
        prompt = (
            "Review this proposed ML preprocessing plan and provide 2-3 concise sentences explaining "
            "why these choices fit the dataset and any caveat a human reviewer should check:\n"
            f"Dataset rows={profile.n_rows}, task={framing.task_type.value}, target={framing.target_column}\n"
            f"Dropped={drop_cols}, numeric={len(numeric_cols)}, categorical={len(categorical_cols)}, "
            f"outliers={outlier_strategy.value}, scaling={scaling.value}, encoding={encoding.value}"
        )
        plan.llm_notes = generate_llm_text(prompt, llm_config, max_tokens=220)

    return plan


def suggest_candidate_models(
    profile: DatasetProfile,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
) -> list[ModelCandidateConfig]:
    """Recommend a balanced suite of Classical ML models and a PyTorch Tabular MLP."""
    n_rows = profile.n_rows
    mlp_hidden = [128, 64] if n_rows >= 400 else [64, 32]
    mlp_epochs = 60 if n_rows >= 300 else 45

    if framing.task_type == TaskType.CLASSIFICATION:
        cw = "balanced" if plan.use_class_weight else None
        return [
            ModelCandidateConfig(
                model_id="logistic_regression",
                display_name="Logistic Regression",
                family=ModelFamily.LOGISTIC_REGRESSION,
                enabled=True,
                hyperparams={"C": 1.0, "max_iter": 1000, "class_weight": cw},
                rationale="Fast, interpretable linear baseline with calibrated probabilities.",
            ),
            ModelCandidateConfig(
                model_id="random_forest",
                display_name="Random Forest Classifier",
                family=ModelFamily.RANDOM_FOREST,
                enabled=True,
                hyperparams={"n_estimators": 200, "max_depth": 12, "class_weight": cw},
                rationale="Strong non-linear ensemble resilient to interactions and mixed feature types.",
            ),
            ModelCandidateConfig(
                model_id="hist_gradient_boosting",
                display_name="HistGradientBoosting Classifier",
                family=ModelFamily.HIST_GRADIENT_BOOSTING,
                enabled=True,
                hyperparams={"max_iter": 150, "learning_rate": 0.08, "max_depth": 6},
                rationale="High-accuracy boosted trees well suited for tabular classification.",
            ),
            ModelCandidateConfig(
                model_id="svm",
                display_name="Support Vector Machine (RBF)",
                family=ModelFamily.SVM,
                enabled=n_rows <= 5000,
                hyperparams={"C": 1.5, "kernel": "rbf", "class_weight": cw},
                rationale="Effective margin-based kernel classifier on scaled tabular datasets.",
            ),
            ModelCandidateConfig(
                model_id="pytorch_mlp",
                display_name="PyTorch Tabular MLP (Neural Net)",
                family=ModelFamily.PYTORCH_MLP,
                enabled=True,
                hyperparams={
                    "hidden_dims": mlp_hidden,
                    "dropout": 0.2,
                    "lr": 0.002,
                    "epochs": mlp_epochs,
                    "batch_size": 32,
                    "weight_decay": 1e-4,
                },
                rationale=(
                    "Deep learning baseline (PyTorch MLP with LayerNorm, ReLU, Dropout, AdamW, "
                    "and early stopping) for smooth non-linear representations."
                ),
            ),
        ]

    return [
        ModelCandidateConfig(
            model_id="ridge_regression",
            display_name="Ridge Regression",
            family=ModelFamily.RIDGE_REGRESSION,
            enabled=True,
            hyperparams={"alpha": 1.0},
            rationale="Regularized linear baseline to measure purely additive linear signal.",
        ),
        ModelCandidateConfig(
            model_id="random_forest",
            display_name="Random Forest Regressor",
            family=ModelFamily.RANDOM_FOREST,
            enabled=True,
            hyperparams={"n_estimators": 200, "max_depth": 14},
            rationale="Robust bagged tree ensemble handling non-linearities and feature interactions.",
        ),
        ModelCandidateConfig(
            model_id="hist_gradient_boosting",
            display_name="HistGradientBoosting Regressor",
            family=ModelFamily.HIST_GRADIENT_BOOSTING,
            enabled=True,
            hyperparams={"max_iter": 180, "learning_rate": 0.07, "max_depth": 6},
            rationale="State-of-the-art histogram boosted trees for structured tabular regression.",
        ),
        ModelCandidateConfig(
            model_id="svm",
            display_name="Support Vector Regressor (RBF)",
            family=ModelFamily.SVM,
            enabled=n_rows <= 5000,
            hyperparams={"C": 2.0, "epsilon": 0.1, "kernel": "rbf"},
            rationale="Smooth kernel regressor effective on scaled moderate-sized datasets.",
        ),
        ModelCandidateConfig(
            model_id="pytorch_mlp",
            display_name="PyTorch Tabular MLP (Neural Net)",
            family=ModelFamily.PYTORCH_MLP,
            enabled=True,
            hyperparams={
                "hidden_dims": mlp_hidden,
                "dropout": 0.15,
                "lr": 0.003,
                "epochs": mlp_epochs,
                "batch_size": 32,
                "weight_decay": 1e-4,
            },
            rationale=(
                "PyTorch neural network regressor with LayerNorm, ReLU, Dropout, AdamW, "
                "and validation early stopping."
            ),
        ),
    ]


def build_executive_summary(
    profile: DatasetProfile,
    framing: ProblemFraming,
    results: list[TrainingResult],
    chosen_model_id: str,
    llm_config: LLMConfig | None = None,
) -> str:
    """Build a crisp executive summary from observed results (optionally enhanced by LLM)."""
    successful = [r for r in results if not r.error]
    chosen = next((r for r in successful if r.model_id == chosen_model_id), None)
    if not chosen and successful:
        chosen = successful[0]

    if not chosen:
        return "No candidate models completed training successfully."

    metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in chosen.metrics.items())
    deterministic = (
        f"On dataset **{profile.dataset_name}** ({profile.n_rows} rows, {profile.n_cols} columns) "
        f"predicting **{framing.target_column}** ({framing.task_type.value}), "
        f"{len(successful)} candidate model(s) were trained and compared. "
        f"The selected champion model is **{chosen.display_name}**, achieving "
        f"**{chosen.primary_metric_name} = {chosen.primary_metric_value:.4f}** ({metrics_str}) "
        f"in {chosen.train_time_sec:.2f}s."
    )

    if llm_config and llm_config.is_enabled:
        leaderboard = [
            f"- {r.display_name}: {r.primary_metric_name}={r.primary_metric_value:.4f}, time={r.train_time_sec:.2f}s"
            for r in successful
        ]
        prompt = (
            "Write a concise 1-paragraph executive summary comparing these ML & PyTorch MLP results. "
            "Cite ONLY the exact numbers below:\n"
            f"Dataset: {profile.dataset_name} ({profile.n_rows} rows), Task: {framing.task_type.value}, "
            f"Target: {framing.target_column}\n"
            f"Selected champion: {chosen.display_name} ({metrics_str})\n"
            "All models:\n" + "\n".join(leaderboard)
        )
        llm_text = generate_llm_text(prompt, llm_config, max_tokens=300)
        if llm_text:
            return llm_text

    return deterministic
