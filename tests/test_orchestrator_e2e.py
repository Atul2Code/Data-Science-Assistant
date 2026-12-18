"""End-to-end tests for the approval-gated orchestrator, reports, and model bundles."""

from __future__ import annotations

import joblib
from pathlib import Path

from adsa.orchestrator import AssistantOrchestrator
from adsa.samples import make_customer_churn_df, make_housing_prices_df
from adsa.state import ScalingStrategy, WorkflowStage


def test_full_classification_workflow_with_human_edits(tmp_path: Path):
    df = make_customer_churn_df(n_rows=220, seed=42)
    orch = AssistantOrchestrator(
        df=df,
        dataset_name="churn_e2e",
        output_root=tmp_path / "outputs",
    )

    s1 = orch.start_inspection()
    assert s1.stage == WorkflowStage.AWAITING_PROBLEM_APPROVAL

    # Gate 1: Approve framing with reviewer note
    s2 = orch.approve_problem_framing(reviewer_note="Looks good", approve=True)
    assert s2.stage == WorkflowStage.AWAITING_PREPROCESSING_APPROVAL
    assert s2.approvals[-1].decision == "approved"

    # Gate 2: Modify scaling & cv_folds
    modified_plan = s2.preprocessing_plan.model_copy(
        update={"scaling": ScalingStrategy.STANDARD, "cv_folds": 3}
    )
    s3 = orch.approve_preprocessing_plan(
        approved_plan=modified_plan, reviewer_note="Switch to StandardScaler", approve=True
    )
    assert s3.stage == WorkflowStage.AWAITING_MODEL_APPROVAL
    assert s3.approvals[-1].decision == "modified"

    # Gate 3: Keep Logistic Regression + Random Forest + PyTorch MLP (fast epochs)
    tuned_candidates = []
    for c in s3.model_candidates:
        if c.model_id in {"logistic_regression", "random_forest", "pytorch_mlp"}:
            hp = dict(c.hyperparams)
            if c.model_id == "pytorch_mlp":
                hp["epochs"] = 10
            elif c.model_id == "random_forest":
                hp["n_estimators"] = 40
            tuned_candidates.append(c.model_copy(update={"enabled": True, "hyperparams": hp}))
        else:
            tuned_candidates.append(c.model_copy(update={"enabled": False}))

    s4 = orch.approve_and_train_models(approved_candidates=tuned_candidates, approve=True)
    assert s4.stage == WorkflowStage.AWAITING_REPORT_APPROVAL
    valid_results = [r for r in s4.training_results if not r.error]
    assert len(valid_results) == 3

    # Gate 4: Override champion to PyTorch MLP explicitly and generate report
    s5 = orch.approve_and_generate_report(
        selected_model_id="pytorch_mlp",
        reviewer_note="Selecting PyTorch MLP for NN evaluation",
        approve=True,
    )
    assert s5.stage == WorkflowStage.COMPLETED
    assert s5.artifacts is not None
    assert s5.artifacts.chosen_model_id == "pytorch_mlp"

    md_path = Path(s5.artifacts.report_markdown_path)
    html_path = Path(s5.artifacts.report_html_path)
    bundle_path = Path(s5.artifacts.model_bundle_path)
    assert md_path.exists()
    assert html_path.exists()
    assert bundle_path.exists()
    assert "Human Approval Audit Trail" in md_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_path.read_text(encoding="utf-8")

    # Verify saved model pipeline can predict on raw input rows
    bundle = joblib.load(bundle_path)
    sample_raw = df.drop(columns=["churn"]).head(5)
    preds = bundle["pipeline"].predict(sample_raw)
    assert len(preds) == 5


def test_full_regression_workflow(tmp_path: Path):
    df = make_housing_prices_df(n_rows=200, seed=5)
    orch = AssistantOrchestrator(
        df=df,
        dataset_name="housing_e2e",
        output_root=tmp_path / "outputs",
    )
    s1 = orch.start_inspection()
    s2 = orch.approve_problem_framing(approve=True)
    s3 = orch.approve_preprocessing_plan(
        s2.preprocessing_plan.model_copy(update={"cv_folds": 3}), approve=True
    )

    cands = []
    for c in s3.model_candidates:
        if c.model_id in {"ridge_regression", "pytorch_mlp"}:
            hp = dict(c.hyperparams)
            if c.model_id == "pytorch_mlp":
                hp["epochs"] = 10
            cands.append(c.model_copy(update={"enabled": True, "hyperparams": hp}))
        else:
            cands.append(c.model_copy(update={"enabled": False}))

    s4 = orch.approve_and_train_models(cands, approve=True)
    s5 = orch.approve_and_generate_report(approve=True)
    assert s5.stage == WorkflowStage.COMPLETED
    assert s5.artifacts is not None
    assert Path(s5.artifacts.report_html_path).exists()


def test_gate_rejection_aborts_cleanly(tmp_path: Path):
    df = make_customer_churn_df(n_rows=120, seed=1)
    orch = AssistantOrchestrator(df=df, dataset_name="abort_test", output_root=tmp_path)
    orch.start_inspection()
    s2 = orch.approve_problem_framing(reviewer_note="Wrong dataset", approve=False)
    assert s2.stage == WorkflowStage.ABORTED
    assert len(s2.approvals) == 1
    assert s2.approvals[0].decision == "rejected"
