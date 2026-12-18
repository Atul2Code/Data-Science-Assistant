"""Human-in-the-loop workflow orchestrator with explicit approval gates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from .advisor import (
    build_executive_summary,
    suggest_candidate_models,
    suggest_preprocessing_plan,
    suggest_problem_framing,
)
from .inspector import infer_task_for_target, inspect_dataframe
from .llm import LLMConfig
from .preprocessor import PreparedData, prepare_datasets
from .reporter import generate_report
from .state import (
    ApprovalRecord,
    ModelCandidateConfig,
    PreprocessingPlan,
    ProblemFraming,
    RunArtifacts,
    TaskType,
    WorkflowSession,
    WorkflowStage,
)
from .trainer import train_and_evaluate_candidates


class AssistantOrchestrator:
    """Stateful step-gated orchestrator for the Autonomous Data Science Assistant."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_name: str = "dataset",
        source_path: str | None = None,
        output_root: str | Path = "outputs",
        llm_config: LLMConfig | None = None,
    ):
        self.df = df.copy()
        self.output_root = Path(output_root)
        self.llm_config = llm_config or LLMConfig.from_env()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = uuid4().hex[:6]
        run_id = f"{ts}_{short_id}"
        self.output_dir = self.output_root / run_id
        self.session = WorkflowSession(run_id=run_id, stage=WorkflowStage.INIT)
        self.dataset_name = dataset_name
        self.source_path = source_path
        self.prepared_data: PreparedData | None = None

    def _require_stage(self, expected: WorkflowStage) -> None:
        if self.session.stage != expected:
            raise RuntimeError(
                f"Invalid workflow transition: expected stage '{expected.value}', "
                f"but current stage is '{self.session.stage.value}'."
            )

    def _persist_session(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "session.json").write_text(
            self.session.model_dump_json(indent=2), encoding="utf-8"
        )

    def start_inspection(self, target_override: str | None = None) -> WorkflowSession:
        """Stage 1: Inspect the dataset and propose problem framing for Gate 1."""
        profile = inspect_dataframe(
            self.df,
            dataset_name=self.dataset_name,
            source_path=self.source_path,
            target_override=target_override,
            llm_config=self.llm_config,
        )
        framing = suggest_problem_framing(profile, target_override=target_override)
        self.session.dataset_profile = profile
        self.session.problem_framing = framing
        self.session.stage = WorkflowStage.AWAITING_PROBLEM_APPROVAL
        return self.session

    def approve_problem_framing(
        self,
        approved_framing: ProblemFraming | None = None,
        reviewer_note: str = "",
        approve: bool = True,
    ) -> WorkflowSession:
        """Gate 1: Human approves/modifies target column, task type, and ignored columns."""
        self._require_stage(WorkflowStage.AWAITING_PROBLEM_APPROVAL)
        assert self.session.dataset_profile is not None
        assert self.session.problem_framing is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 1: Problem Framing",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer at problem framing gate.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        proposed = self.session.problem_framing
        chosen = approved_framing or proposed

        # Ensure task type & metric stay valid if user switched target without changing task
        if chosen.target_column != proposed.target_column and approved_framing is not None:
            if chosen.target_column in self.df.columns and chosen.task_type == proposed.task_type:
                inferred = infer_task_for_target(self.df[chosen.target_column])
                if approved_framing.task_type == proposed.task_type:
                    chosen = chosen.model_copy(
                        update={
                            "task_type": inferred,
                            "primary_metric": (
                                "f1_weighted" if inferred == TaskType.CLASSIFICATION else "r2"
                            ),
                        }
                    )

        changes: list[str] = []
        if chosen.target_column != proposed.target_column:
            changes.append(f"target: {proposed.target_column} -> {chosen.target_column}")
        if chosen.task_type != proposed.task_type:
            changes.append(f"task: {proposed.task_type.value} -> {chosen.task_type.value}")
        if set(chosen.ignored_columns) != set(proposed.ignored_columns):
            changes.append(f"ignored_columns: {proposed.ignored_columns} -> {chosen.ignored_columns}")
        if chosen.primary_metric != proposed.primary_metric:
            changes.append(f"primary_metric: {proposed.primary_metric} -> {chosen.primary_metric}")

        self.session.problem_framing = chosen
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 1: Problem Framing",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        # Generate Stage 2 preprocessing plan
        plan = suggest_preprocessing_plan(
            self.session.dataset_profile, chosen, llm_config=self.llm_config
        )
        self.session.preprocessing_plan = plan
        self.session.stage = WorkflowStage.AWAITING_PREPROCESSING_APPROVAL
        return self.session

    def approve_preprocessing_plan(
        self,
        approved_plan: PreprocessingPlan | None = None,
        reviewer_note: str = "",
        approve: bool = True,
    ) -> WorkflowSession:
        """Gate 2: Human approves/modifies preprocessing steps, split, and CV folds."""
        self._require_stage(WorkflowStage.AWAITING_PREPROCESSING_APPROVAL)
        assert self.session.dataset_profile is not None
        assert self.session.problem_framing is not None
        assert self.session.preprocessing_plan is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 2: Preprocessing Plan",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer at preprocessing gate.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        proposed = self.session.preprocessing_plan
        chosen = approved_plan or proposed

        changes: list[str] = []
        for field in (
            "drop_duplicates",
            "drop_columns",
            "numeric_impute",
            "categorical_impute",
            "outlier_strategy",
            "scaling",
            "categorical_encoding",
            "test_size",
            "cv_folds",
            "use_class_weight",
        ):
            old_v = getattr(proposed, field)
            new_v = getattr(chosen, field)
            if old_v != new_v:
                changes.append(f"{field}: {old_v} -> {new_v}")

        self.session.preprocessing_plan = chosen
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 2: Preprocessing Plan",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        # Generate Stage 3 candidate models
        candidates = suggest_candidate_models(
            self.session.dataset_profile, self.session.problem_framing, chosen
        )
        self.session.model_candidates = candidates
        self.session.stage = WorkflowStage.AWAITING_MODEL_APPROVAL
        return self.session

    def approve_and_train_models(
        self,
        approved_candidates: list[ModelCandidateConfig] | None = None,
        reviewer_note: str = "",
        approve: bool = True,
        progress_callback: Any | None = None,
    ) -> WorkflowSession:
        """Gate 3: Human approves candidate models & hyperparameters, then runs training."""
        self._require_stage(WorkflowStage.AWAITING_MODEL_APPROVAL)
        assert self.session.problem_framing is not None
        assert self.session.preprocessing_plan is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 3: Candidate Models",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer before model training.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        proposed = self.session.model_candidates
        chosen = approved_candidates if approved_candidates is not None else proposed

        changes: list[str] = []
        prop_map = {c.model_id: c for c in proposed}
        for c in chosen:
            prev = prop_map.get(c.model_id)
            if prev is None:
                changes.append(f"added {c.model_id}")
            else:
                if prev.enabled != c.enabled:
                    changes.append(f"{c.model_id}.enabled: {prev.enabled} -> {c.enabled}")
                if prev.hyperparams != c.hyperparams:
                    changes.append(f"{c.model_id}.hyperparams updated")

        self.session.model_candidates = chosen
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 3: Candidate Models",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        # Execute approved preprocessing + training
        self.prepared_data = prepare_datasets(
            self.df, self.session.problem_framing, self.session.preprocessing_plan
        )
        results = train_and_evaluate_candidates(
            prepared=self.prepared_data,
            framing=self.session.problem_framing,
            plan=self.session.preprocessing_plan,
            candidates=chosen,
            models_dir=self.output_dir / "models",
            progress_callback=progress_callback,
        )
        self.session.training_results = results
        valid = [r for r in results if not r.error]
        self.session.recommended_model_id = valid[0].model_id if valid else None
        self.session.selected_model_id = self.session.recommended_model_id
        self.session.stage = WorkflowStage.AWAITING_REPORT_APPROVAL
        return self.session

    def approve_and_generate_report(
        self,
        selected_model_id: str | None = None,
        reviewer_note: str = "",
        approve: bool = True,
    ) -> WorkflowSession:
        """Gate 4: Human confirms final champion model and approves report/artifact export."""
        self._require_stage(WorkflowStage.AWAITING_REPORT_APPROVAL)
        assert self.session.dataset_profile is not None
        assert self.session.problem_framing is not None
        assert self.session.preprocessing_plan is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 4: Champion & Report",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer at report approval gate.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        chosen_id = selected_model_id or self.session.recommended_model_id
        if not chosen_id:
            raise RuntimeError("No valid trained model is available to finalize the report.")

        changes: list[str] = []
        if (
            self.session.recommended_model_id
            and chosen_id != self.session.recommended_model_id
        ):
            changes.append(
                f"champion override: {self.session.recommended_model_id} -> {chosen_id}"
            )

        self.session.selected_model_id = chosen_id
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 4: Champion & Report",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        summary = build_executive_summary(
            profile=self.session.dataset_profile,
            framing=self.session.problem_framing,
            results=self.session.training_results,
            chosen_model_id=chosen_id,
            llm_config=self.llm_config,
        )
        self.session.llm_report_narrative = summary

        artifacts: RunArtifacts = generate_report(
            run_id=self.session.run_id,
            output_dir=self.output_dir,
            profile=self.session.dataset_profile,
            framing=self.session.problem_framing,
            plan=self.session.preprocessing_plan,
            results=self.session.training_results,
            chosen_model_id=chosen_id,
            approvals=self.session.approvals,
            executive_summary=summary,
            cleaning_summary=self.prepared_data.cleaning_summary if self.prepared_data else None,
        )
        self.session.artifacts = artifacts
        self.session.stage = WorkflowStage.COMPLETED
        self._persist_session()
        return self.session
