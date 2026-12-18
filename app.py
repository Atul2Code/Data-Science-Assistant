"""Simple, friendly Streamlit UI for the Autonomous Data Science Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from adsa.llm import LLMConfig
from adsa.orchestrator import AssistantOrchestrator
from adsa.samples import SAMPLE_DESCRIPTIONS, load_sample_dataset
from adsa.state import (
    CategoricalEncodingStrategy,
    CategoricalImputeStrategy,
    ModelFamily,
    NumericImputeStrategy,
    OutlierStrategy,
    ScalingStrategy,
    TaskType,
    WorkflowStage,
)

st.set_page_config(
    page_title="Autonomous Data Science Assistant",
    page_icon="✨",
    layout="wide",
)


def _init_state() -> None:
    for key, val in {
        "orchestrator": None,
        "raw_df": None,
        "dataset_name": None,
        "source_path": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_uploaded_df(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".tsv"):
        return pd.read_csv(uploaded_file, sep="\t")
    if name.endswith((".parquet", ".pq")):
        return pd.read_parquet(uploaded_file)
    if name.endswith(".json"):
        return pd.read_json(uploaded_file)
    raise ValueError("Please upload a CSV, TSV, Parquet, or JSON file.")


def _render_progress(stage: WorkflowStage | None) -> None:
    steps = [
        ("1. Load & Inspect Data", WorkflowStage.INIT),
        ("2. Confirm Target", WorkflowStage.AWAITING_PROBLEM_APPROVAL),
        ("3. Approve Cleaning", WorkflowStage.AWAITING_PREPROCESSING_APPROVAL),
        ("4. Choose & Train Models", WorkflowStage.AWAITING_MODEL_APPROVAL),
        ("5. Compare & Approve", WorkflowStage.AWAITING_REPORT_APPROVAL),
        ("6. Final Report", WorkflowStage.COMPLETED),
    ]
    order = {s: i for i, (_, s) in enumerate(steps)}
    curr = -1 if stage is None else order.get(stage, -1)

    st.sidebar.markdown("### Steps")
    if stage == WorkflowStage.ABORTED:
        st.sidebar.warning("Run stopped by user.")
        return

    for idx, (label, _) in enumerate(steps):
        if idx < curr or stage == WorkflowStage.COMPLETED:
            st.sidebar.markdown(f"✅ {label}")
        elif idx == curr:
            st.sidebar.markdown(f"👉 **{label}**")
        else:
            st.sidebar.markdown(f"⬜ {label}")


def main() -> None:
    _init_state()

    st.title("Autonomous Data Science Assistant")
    st.write(
        "A simple, step-by-step assistant that inspects your data, suggests cleaning, "
        "trains ML + PyTorch Neural Net models, and creates a report — **asking for your approval at each step**."
    )

    with st.sidebar:
        st.header("1. Pick Your Data")
        source_mode = st.radio("Source", ["Sample Dataset", "Upload CSV"], index=0)

        selected_sample = None
        uploaded = None
        if source_mode == "Sample Dataset":
            selected_sample = st.selectbox(
                "Sample",
                list(SAMPLE_DESCRIPTIONS.keys()),
                format_func=lambda k: k.replace("_", " ").title(),
            )
        else:
            uploaded = st.file_uploader("Upload CSV / Parquet", type=["csv", "tsv", "parquet", "json"])

        with st.expander("Optional: AI Summary Key", expanded=False):
            st.caption("Works completely offline without any key.")
            env_cfg = LLMConfig.from_env()
            provider = st.selectbox(
                "Provider",
                ["none", "gemini", "openai"],
                index=["none", "gemini", "openai"].index(env_cfg.provider),
            )
            api_key = ""
            if provider != "none":
                api_key = st.text_input("API Key", value=env_cfg.api_key or "", type="password")
            llm_config = LLMConfig(provider=provider, api_key=api_key or None)

        if st.button("Load / Start Fresh", use_container_width=True):
            st.session_state.orchestrator = None
            try:
                if source_mode == "Sample Dataset" and selected_sample:
                    df, _ = load_sample_dataset(selected_sample)
                    st.session_state.raw_df = df
                    st.session_state.dataset_name = selected_sample
                    st.session_state.source_path = f"sample://{selected_sample}"
                elif uploaded is not None:
                    st.session_state.raw_df = _load_uploaded_df(uploaded)
                    st.session_state.dataset_name = uploaded.name
                    st.session_state.source_path = uploaded.name
                else:
                    st.warning("Upload a file first or pick a sample dataset.")
            except Exception as exc:
                st.error(f"Could not load file: {exc}")

        orch: AssistantOrchestrator | None = st.session_state.orchestrator
        _render_progress(orch.session.stage if orch else None)

    if st.session_state.raw_df is None and source_mode == "Sample Dataset" and selected_sample:
        df, _ = load_sample_dataset(selected_sample)
        st.session_state.raw_df = df
        st.session_state.dataset_name = selected_sample
        st.session_state.source_path = f"sample://{selected_sample}"

    raw_df: pd.DataFrame | None = st.session_state.raw_df
    orch: AssistantOrchestrator | None = st.session_state.orchestrator

    if raw_df is None:
        st.info("Choose a sample dataset or upload a CSV in the sidebar to begin.")
        return

    # ------------------------------------------------------------------
    # STEP 0: Preview & Start
    # ------------------------------------------------------------------
    if orch is None:
        st.subheader(f"Preview: {st.session_state.dataset_name}")
        c1, c2 = st.columns(2)
        c1.metric("Rows", raw_df.shape[0])
        c2.metric("Columns", raw_df.shape[1])
        st.dataframe(raw_df.head(10), use_container_width=True)

        if st.button("Inspect Dataset", type="primary"):
            new_orch = AssistantOrchestrator(
                df=raw_df,
                dataset_name=st.session_state.dataset_name or "dataset",
                source_path=st.session_state.source_path,
                llm_config=llm_config,
            )
            with st.spinner("Inspecting dataset..."):
                new_orch.start_inspection()
            st.session_state.orchestrator = new_orch
            st.rerun()
        return

    session = orch.session

    # ------------------------------------------------------------------
    # STEP 1 / GATE 1: Inspection & Target Confirmation
    # ------------------------------------------------------------------
    if session.stage == WorkflowStage.AWAITING_PROBLEM_APPROVAL:
        profile = session.dataset_profile
        framing = session.problem_framing
        assert profile is not None and framing is not None

        st.subheader("Step 1: What the Assistant Found")
        k1, k2, k3 = st.columns(3)
        k1.metric("Rows", profile.n_rows)
        k2.metric("Columns", profile.n_cols)
        k3.metric("Duplicate Rows", profile.duplicate_rows)

        if profile.llm_summary:
            st.info(profile.llm_summary)

        if profile.warnings:
            with st.expander(f"Things to watch out for ({len(profile.warnings)})", expanded=True):
                for w in profile.warnings[:8]:
                    st.write(f"• {w}")

        with st.expander("View Column Details", expanded=False):
            col_df = pd.DataFrame(
                [
                    {
                        "Column": c.name,
                        "Type": c.inferred_kind.value,
                        "Missing %": c.missing_pct,
                        "Unique Values": c.unique_count,
                    }
                    for c in profile.columns
                ]
            )
            st.dataframe(col_df, use_container_width=True)

        st.divider()
        st.subheader("Approval 1: Confirm What to Predict")
        all_cols = [c.name for c in profile.columns]

        with st.form("gate1"):
            c1, c2 = st.columns(2)
            target_col = c1.selectbox(
                "Column to Predict (Target)",
                all_cols,
                index=all_cols.index(framing.target_column) if framing.target_column in all_cols else 0,
            )
            task_str = c2.selectbox(
                "Problem Type",
                [TaskType.CLASSIFICATION.value, TaskType.REGRESSION.value],
                index=0 if framing.task_type == TaskType.CLASSIFICATION else 1,
                format_func=lambda x: "Classification (Categories)" if x == "classification" else "Regression (Numbers)",
            )
            ignored = st.multiselect(
                "Columns to Ignore (like IDs)",
                [c for c in all_cols if c != target_col],
                default=[c for c in framing.ignored_columns if c != target_col],
            )
            b1, b2 = st.columns([3, 1])
            ok = b1.form_submit_button("Approve & Suggest Cleaning", type="primary", use_container_width=True)
            stop = b2.form_submit_button("Cancel", use_container_width=True)

        if ok:
            metric = "f1_weighted" if task_str == "classification" else "r2"
            orch.approve_problem_framing(
                framing.model_copy(
                    update={
                        "target_column": target_col,
                        "task_type": TaskType(task_str),
                        "ignored_columns": ignored,
                        "primary_metric": metric,
                    }
                ),
                approve=True,
            )
            st.rerun()
        elif stop:
            orch.approve_problem_framing(approve=False)
            st.rerun()
        return

    # ------------------------------------------------------------------
    # STEP 2 / GATE 2: Cleaning & Preprocessing Approval
    # ------------------------------------------------------------------
    if session.stage == WorkflowStage.AWAITING_PREPROCESSING_APPROVAL:
        profile = session.dataset_profile
        framing = session.problem_framing
        plan = session.preprocessing_plan
        assert profile is not None and framing is not None and plan is not None

        st.subheader("Step 2: Suggested Data Cleaning")
        for r in plan.rationale:
            st.write(f"• {r}")
        if plan.llm_notes:
            st.info(plan.llm_notes)

        st.divider()
        st.subheader("Approval 2: Confirm Cleaning Plan")
        available = [c.name for c in profile.columns if c.name != framing.target_column]

        with st.form("gate2"):
            c1, c2, c3 = st.columns(3)
            drop_dups = c1.checkbox("Remove duplicate rows", value=plan.drop_duplicates)
            clip_outliers = c2.checkbox(
                "Clip extreme outliers",
                value=(plan.outlier_strategy == OutlierStrategy.IQR_CLIP),
            )
            scale_data = c3.checkbox(
                "Scale numeric features",
                value=(plan.scaling != ScalingStrategy.NONE),
            )

            drop_cols = st.multiselect(
                "Columns to Drop",
                available,
                default=[c for c in plan.drop_columns if c in available],
            )

            with st.expander("Advanced Options (Optional)", expanded=False):
                a1, a2 = st.columns(2)
                test_size = a1.slider("Test set size", 0.1, 0.4, float(plan.test_size), 0.05)
                cv_folds = a2.slider("Cross-validation folds", 2, 10, int(plan.cv_folds), 1)
                a3, a4 = st.columns(2)
                num_imp = a3.selectbox(
                    "Fill missing numbers with",
                    [e.value for e in NumericImputeStrategy],
                    index=[e.value for e in NumericImputeStrategy].index(plan.numeric_impute.value),
                )
                encoding = a4.selectbox(
                    "Encode text categories using",
                    [e.value for e in CategoricalEncodingStrategy],
                    index=[e.value for e in CategoricalEncodingStrategy].index(plan.categorical_encoding.value),
                )

            b1, b2 = st.columns([3, 1])
            ok = b1.form_submit_button("Approve & Pick Models", type="primary", use_container_width=True)
            stop = b2.form_submit_button("Cancel", use_container_width=True)

        if ok:
            num_cols = [c for c in plan.numeric_columns if c not in drop_cols]
            cat_cols = [c for c in plan.categorical_columns if c not in drop_cols]
            chosen_scaling = (
                (ScalingStrategy.ROBUST if clip_outliers else ScalingStrategy.STANDARD)
                if scale_data
                else ScalingStrategy.NONE
            )
            orch.approve_preprocessing_plan(
                plan.model_copy(
                    update={
                        "drop_duplicates": drop_dups,
                        "drop_columns": drop_cols,
                        "numeric_columns": num_cols,
                        "categorical_columns": cat_cols,
                        "outlier_strategy": OutlierStrategy.IQR_CLIP if clip_outliers else OutlierStrategy.NONE,
                        "scaling": chosen_scaling,
                        "numeric_impute": NumericImputeStrategy(num_imp),
                        "categorical_impute": CategoricalImputeStrategy.MOST_FREQUENT,
                        "categorical_encoding": CategoricalEncodingStrategy(encoding),
                        "test_size": test_size,
                        "cv_folds": cv_folds,
                    }
                ),
                approve=True,
            )
            st.rerun()
        elif stop:
            orch.approve_preprocessing_plan(approve=False)
            st.rerun()
        return

    # ------------------------------------------------------------------
    # STEP 3 / GATE 3: Candidate Models Approval
    # ------------------------------------------------------------------
    if session.stage == WorkflowStage.AWAITING_MODEL_APPROVAL:
        st.subheader("Step 3 & Approval 3: Choose Models to Train")
        st.write("The assistant recommends comparing these Classical ML models and a PyTorch Neural Network:")

        updated_candidates = []
        with st.form("gate3"):
            for cand in session.model_candidates:
                hp = dict(cand.hyperparams)
                col_a, col_b = st.columns([1, 3])
                enabled = col_a.checkbox(cand.display_name, value=cand.enabled, key=f"en_{cand.model_id}")
                col_b.caption(cand.rationale)

                if cand.family == ModelFamily.PYTORCH_MLP:
                    with st.expander("Neural Net Settings (Optional)", expanded=False):
                        s1, s2 = st.columns(2)
                        epochs = s1.slider("Training Epochs", 10, 150, int(hp.get("epochs", 50)), key=f"ep_{cand.model_id}")
                        lr = s2.selectbox("Learning Rate", [0.001, 0.002, 0.005, 0.01], index=1, key=f"lr_{cand.model_id}")
                        hp.update({"epochs": int(epochs), "lr": float(lr)})

                updated_candidates.append(cand.model_copy(update={"enabled": enabled, "hyperparams": hp}))

            b1, b2 = st.columns([3, 1])
            ok = b1.form_submit_button("Approve & Train Models", type="primary", use_container_width=True)
            stop = b2.form_submit_button("Cancel", use_container_width=True)

        if ok:
            if not any(c.enabled for c in updated_candidates):
                st.error("Please select at least one model.")
            else:
                prog = st.progress(0.0, text="Training models...")

                def _cb(idx: int, total: int, name: str) -> None:
                    prog.progress(idx / max(total, 1), text=f"Training {idx}/{total}: {name}...")

                orch.approve_and_train_models(updated_candidates, approve=True, progress_callback=_cb)
                st.rerun()
        elif stop:
            orch.approve_and_train_models(approve=False)
            st.rerun()
        return

    # ------------------------------------------------------------------
    # STEP 4 / GATE 4: Compare Results & Approve Winner
    # ------------------------------------------------------------------
    if session.stage == WorkflowStage.AWAITING_REPORT_APPROVAL:
        results = session.training_results
        valid = [r for r in results if not r.error]

        st.subheader("Step 4: Model Comparison Results")
        table_rows = [
            {
                "Rank": i,
                "Model": r.display_name,
                "Score": r.primary_metric_value,
                "CV Avg": r.cv_score_mean,
                "Time (s)": r.train_time_sec,
            }
            for i, r in enumerate(valid, start=1)
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

        if valid:
            fig = px.bar(
                x=[r.primary_metric_value for r in valid],
                y=[r.display_name for r in valid],
                orientation="h",
                labels={"x": valid[0].primary_metric_name.upper(), "y": "Model"},
                title="Which Model Performed Best?",
                text=[f"{r.primary_metric_value:.3f}" for r in valid],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

            mlp_res = next((r for r in valid if r.epoch_history), None)
            if mlp_res:
                ep_df = pd.DataFrame([h.model_dump() for h in mlp_res.epoch_history])
                fig_nn = go.Figure()
                fig_nn.add_trace(go.Scatter(x=ep_df["epoch"], y=ep_df["train_loss"], mode="lines", name="Train Loss"))
                if ep_df["val_loss"].notna().any():
                    fig_nn.add_trace(go.Scatter(x=ep_df["epoch"], y=ep_df["val_loss"], mode="lines", name="Validation Loss"))
                fig_nn.update_layout(title="PyTorch Neural Network Learning Curve", xaxis_title="Epoch", yaxis_title="Loss")
                st.plotly_chart(fig_nn, use_container_width=True)

        st.divider()
        st.subheader("Approval 4: Pick Final Winner & Create Report")
        if not valid:
            st.error("No models succeeded.")
            return

        options = {r.model_id: f"{r.display_name} ({r.primary_metric_name}: {r.primary_metric_value:.4f})" for r in valid}
        with st.form("gate4"):
            chosen_id = st.selectbox("Final Model", list(options.keys()), format_func=lambda k: options[k], index=0)
            b1, b2 = st.columns([3, 1])
            ok = b1.form_submit_button("Approve & Generate Report", type="primary", use_container_width=True)
            stop = b2.form_submit_button("Cancel", use_container_width=True)

        if ok:
            with st.spinner("Creating report..."):
                orch.approve_and_generate_report(selected_model_id=chosen_id, approve=True)
            st.rerun()
        elif stop:
            orch.approve_and_generate_report(approve=False)
            st.rerun()
        return

    # ------------------------------------------------------------------
    # STEP 5: Final Report
    # ------------------------------------------------------------------
    if session.stage == WorkflowStage.COMPLETED and session.artifacts is not None:
        art = session.artifacts
        st.success(f"Done! Winning Model: **{art.chosen_model_name}**")
        st.write(session.llm_report_narrative or "")

        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download HTML Report",
            Path(art.report_html_path).read_bytes(),
            file_name=f"{art.run_id}_report.html",
            mime="text/html",
            use_container_width=True,
        )
        d2.download_button(
            "Download Markdown Report",
            Path(art.report_markdown_path).read_bytes(),
            file_name=f"{art.run_id}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        if art.model_bundle_path and Path(art.model_bundle_path).exists():
            d3.download_button(
                "Download Trained Model",
                Path(art.model_bundle_path).read_bytes(),
                file_name=f"{art.chosen_model_id}.joblib",
                use_container_width=True,
            )

        if art.chart_paths:
            cols = st.columns(2)
            for idx, (name, p) in enumerate(art.chart_paths.items()):
                cols[idx % 2].image(p, caption=name.replace("_", " ").title(), use_container_width=True)

        with st.expander("View Full Report", expanded=False):
            st.markdown(Path(art.report_markdown_path).read_text(encoding="utf-8"))
        return

    if session.stage == WorkflowStage.ABORTED:
        st.warning("Workflow cancelled. Click 'Load / Start Fresh' in the sidebar to run again.")


if __name__ == "__main__":
    main()
