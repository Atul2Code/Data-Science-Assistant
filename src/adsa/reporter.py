"""Automated Markdown and self-contained HTML report generation with embedded charts."""

from __future__ import annotations

import base64
import html
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .state import (
    ApprovalRecord,
    DatasetProfile,
    PreprocessingPlan,
    ProblemFraming,
    RunArtifacts,
    TaskType,
    TrainingResult,
)


def _save_fig_b64(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data = out_path.read_bytes()
    return base64.b64encode(data).decode("ascii")


def _plot_model_comparison(
    results: list[TrainingResult], chosen_id: str, out_path: Path
) -> str | None:
    valid = [r for r in results if not r.error]
    if not valid:
        return None

    names = [r.display_name for r in reversed(valid)]
    scores = [r.primary_metric_value for r in reversed(valid)]
    colors = [
        "#2563eb" if r.model_id == chosen_id else "#94a3b8" for r in reversed(valid)
    ]

    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.7 * len(valid) + 1.2)))
    bars = ax.barh(names, scores, color=colors, edgecolor="#1e293b", linewidth=0.5)
    metric_label = valid[0].primary_metric_name
    ax.set_xlabel(metric_label.upper())
    ax.set_title(f"Candidate Model Comparison ({metric_label})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {val:.4f}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return _save_fig_b64(fig, out_path)


def _plot_champion_diagnostics(chosen: TrainingResult, out_path: Path) -> str | None:
    if chosen.task_type == TaskType.CLASSIFICATION and chosen.confusion_matrix:
        cm = np.asarray(chosen.confusion_matrix, dtype=int)
        labels = chosen.class_labels or [str(i) for i in range(cm.shape[0])]
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix — {chosen.display_name}")

        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#0f172a",
                    fontweight="bold",
                )
        fig.tight_layout()
        return _save_fig_b64(fig, out_path)

    if (
        chosen.task_type == TaskType.REGRESSION
        and chosen.y_test_sample
        and chosen.y_pred_sample
    ):
        yt = np.asarray(chosen.y_test_sample, dtype=float)
        yp = np.asarray(chosen.y_pred_sample, dtype=float)
        residuals = yt - yp

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
        axes[0].scatter(yt, yp, alpha=0.65, color="#2563eb", edgecolors="white", linewidth=0.4)
        lo = min(float(yt.min()), float(yp.min()))
        hi = max(float(yt.max()), float(yp.max()))
        axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.4, label="Ideal y = x")
        axes[0].set_xlabel("Actual Target")
        axes[0].set_ylabel("Predicted Target")
        axes[0].set_title(f"Actual vs Predicted — {chosen.display_name}")
        axes[0].legend()
        axes[0].grid(alpha=0.35)

        axes[1].hist(residuals, bins=22, color="#0ea5e9", edgecolor="#0f172a", alpha=0.8)
        axes[1].axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.3)
        axes[1].set_xlabel("Residual (Actual - Predicted)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Residual Distribution")
        axes[1].grid(alpha=0.35)

        fig.tight_layout()
        return _save_fig_b64(fig, out_path)

    return None


def _plot_feature_importances(chosen: TrainingResult, out_path: Path) -> str | None:
    if not chosen.feature_importances:
        return None
    items = list(chosen.feature_importances.items())[:10]
    names = [k for k, _ in reversed(items)]
    vals = [v for _, v in reversed(items)]

    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.45 * len(items) + 1.1)))
    ax.barh(names, vals, color="#0d9488", edgecolor="#134e4a", linewidth=0.5)
    ax.set_xlabel("Normalized Importance")
    ax.set_title(f"Top Feature Importances — {chosen.display_name}")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _save_fig_b64(fig, out_path)


def _plot_mlp_curves(results: list[TrainingResult], out_path: Path) -> str | None:
    mlp = next((r for r in results if not r.error and r.epoch_history), None)
    if not mlp:
        return None

    epochs = [h.epoch for h in mlp.epoch_history]
    tr_loss = [h.train_loss for h in mlp.epoch_history]
    val_loss = [h.val_loss for h in mlp.epoch_history if h.val_loss is not None]
    val_score = [h.val_score for h in mlp.epoch_history if h.val_score is not None]

    fig, axes = plt.subplots(1, 2 if val_score else 1, figsize=(10.2 if val_score else 6.0, 4.0))
    ax0 = axes[0] if isinstance(axes, np.ndarray) else axes
    ax0.plot(epochs, tr_loss, label="Train Loss", color="#2563eb", linewidth=2)
    if len(val_loss) == len(epochs):
        ax0.plot(epochs, val_loss, label="Val Loss", color="#f97316", linewidth=2)
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.set_title(f"{mlp.display_name} — Training Curve")
    ax0.legend()
    ax0.grid(alpha=0.35)

    if val_score and isinstance(axes, np.ndarray):
        axes[1].plot(epochs[: len(val_score)], val_score, color="#16a34a", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Score")
        axes[1].set_title("Validation Performance vs Epoch")
        axes[1].grid(alpha=0.35)

    fig.tight_layout()
    return _save_fig_b64(fig, out_path)


def generate_report(
    run_id: str,
    output_dir: Path,
    profile: DatasetProfile,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
    results: list[TrainingResult],
    chosen_model_id: str,
    approvals: list[ApprovalRecord],
    executive_summary: str,
    cleaning_summary: dict | None = None,
) -> RunArtifacts:
    """Generate charts, Markdown report, and self-contained HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"

    successful = [r for r in results if not r.error]
    chosen = next((r for r in successful if r.model_id == chosen_model_id), None)
    if chosen is None and successful:
        chosen = successful[0]
    if chosen is None:
        raise ValueError("Cannot generate report: no successfully trained models.")

    chart_paths: dict[str, str] = {}
    chart_b64: dict[str, str] = {}

    p_comp = charts_dir / "model_comparison.png"
    b64 = _plot_model_comparison(results, chosen.model_id, p_comp)
    if b64:
        chart_paths["model_comparison"] = str(p_comp)
        chart_b64["model_comparison"] = b64

    p_diag = charts_dir / "champion_diagnostics.png"
    b64 = _plot_champion_diagnostics(chosen, p_diag)
    if b64:
        chart_paths["champion_diagnostics"] = str(p_diag)
        chart_b64["champion_diagnostics"] = b64

    p_fi = charts_dir / "feature_importance.png"
    b64 = _plot_feature_importances(chosen, p_fi)
    if b64:
        chart_paths["feature_importance"] = str(p_fi)
        chart_b64["feature_importance"] = b64

    p_mlp = charts_dir / "pytorch_mlp_curves.png"
    b64 = _plot_mlp_curves(results, p_mlp)
    if b64:
        chart_paths["pytorch_mlp_curves"] = str(p_mlp)
        chart_b64["pytorch_mlp_curves"] = b64

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Build Markdown content
    md_lines: list[str] = [
        f"# Autonomous Data Science Assistant Report — `{profile.dataset_name}`",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Generated:** {generated_at}",
        f"- **Task:** `{framing.task_type.value}` predicting `{framing.target_column}`",
        f"- **Selected Champion Model:** **{chosen.display_name}** (`{chosen.primary_metric_name} = {chosen.primary_metric_value:.4f}`)",
        "",
        "## 1. Executive Summary",
        "",
        executive_summary,
        "",
        "## 2. Dataset Inspection Summary",
        "",
        f"- **Dimensions:** {profile.n_rows} rows × {profile.n_cols} columns ({profile.memory_mb:.3f} MB)",
        f"- **Duplicate Rows:** {profile.duplicate_rows}",
        f"- **Warnings Detected:** {len(profile.warnings)}",
        "",
    ]

    if profile.warnings:
        md_lines.append("### Data Quality Findings")
        for w in profile.warnings[:15]:
            md_lines.append(f"- {w}")
        md_lines.append("")

    md_lines.extend(
        [
            "## 3. Human-Approved Preprocessing Plan",
            "",
            f"- **Drop Duplicates:** `{plan.drop_duplicates}`",
            f"- **Dropped Columns:** `{plan.drop_columns}`",
            f"- **Numeric Features ({len(plan.numeric_columns)}):** impute=`{plan.numeric_impute.value}`, outliers=`{plan.outlier_strategy.value}`, scaling=`{plan.scaling.value}`",
            f"- **Categorical Features ({len(plan.categorical_columns)}):** impute=`{plan.categorical_impute.value}`, encoding=`{plan.categorical_encoding.value}`",
            f"- **Train/Test Split & CV:** test_size=`{plan.test_size:.0%}`, cv_folds=`{plan.cv_folds}`, class_weight=`{plan.use_class_weight}`",
            "",
        ]
    )
    if cleaning_summary:
        md_lines.append(
            f"- **Rows After Cleaning:** {cleaning_summary.get('clean_rows')} "
            f"(train={cleaning_summary.get('train_rows')}, test={cleaning_summary.get('test_rows')}, "
            f"transformed_features={cleaning_summary.get('transformed_features')})"
        )
        md_lines.append("")

    md_lines.extend(["## 4. Candidate Model Comparison", ""])
    if framing.task_type == TaskType.CLASSIFICATION:
        md_lines.append("| Rank | Model | CV F1 (mean±std) | Accuracy | F1 Weighted | ROC-AUC | Time (s) | Status |")
        md_lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
        for idx, r in enumerate(results, start=1):
            if r.error:
                md_lines.append(f"| {idx} | {r.display_name} | - | - | - | - | {r.train_time_sec:.2f} | Failed: {r.error} |")
            else:
                cv_str = f"{r.cv_score_mean:.4f}±{r.cv_score_std:.4f}" if r.cv_score_mean is not None else "-"
                auc_str = f"{r.metrics['roc_auc']:.4f}" if "roc_auc" in r.metrics else "-"
                badge = "Champion" if r.model_id == chosen.model_id else "Trained"
                md_lines.append(
                    f"| {idx} | {r.display_name} | {cv_str} | {r.metrics.get('accuracy', 0):.4f} | "
                    f"{r.metrics.get('f1_weighted', 0):.4f} | {auc_str} | {r.train_time_sec:.2f} | {badge} |"
                )
    else:
        md_lines.append("| Rank | Model | CV R² (mean±std) | Test R² | RMSE | MAE | Time (s) | Status |")
        md_lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
        for idx, r in enumerate(results, start=1):
            if r.error:
                md_lines.append(f"| {idx} | {r.display_name} | - | - | - | - | {r.train_time_sec:.2f} | Failed: {r.error} |")
            else:
                cv_str = f"{r.cv_score_mean:.4f}±{r.cv_score_std:.4f}" if r.cv_score_mean is not None else "-"
                badge = "Champion" if r.model_id == chosen.model_id else "Trained"
                md_lines.append(
                    f"| {idx} | {r.display_name} | {cv_str} | {r.metrics.get('r2', 0):.4f} | "
                    f"{r.metrics.get('rmse', 0):.4f} | {r.metrics.get('mae', 0):.4f} | {r.train_time_sec:.2f} | {badge} |"
                )
    md_lines.append("")

    if chart_paths:
        md_lines.append("## 5. Visual Diagnostics")
        md_lines.append("")
        for key, path_str in chart_paths.items():
            title = key.replace("_", " ").title()
            md_lines.append(f"### {title}")
            md_lines.append(f"![{title}](charts/{Path(path_str).name})")
            md_lines.append("")

    md_lines.extend(["## 6. Human Approval Audit Trail", ""])
    if approvals:
        md_lines.append("| Timestamp (UTC) | Gate | Decision | Reviewer Note | Changes |")
        md_lines.append("|---|---|---|---|---|")
        for rec in approvals:
            changes = "; ".join(rec.changes_summary) if rec.changes_summary else "None"
            note = rec.reviewer_note or "-"
            md_lines.append(f"| {rec.timestamp_utc} | {rec.gate} | `{rec.decision}` | {note} | {changes} |")
    else:
        md_lines.append("No approval records logged.")
    md_lines.append("")

    md_path = output_dir / "report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Build self-contained HTML report
    html_path = output_dir / "report.html"
    html_content = _render_html_report(
        run_id=run_id,
        generated_at=generated_at,
        profile=profile,
        framing=framing,
        plan=plan,
        results=results,
        chosen=chosen,
        approvals=approvals,
        executive_summary=executive_summary,
        cleaning_summary=cleaning_summary,
        chart_b64=chart_b64,
    )
    html_path.write_text(html_content, encoding="utf-8")

    return RunArtifacts(
        run_id=run_id,
        output_dir=str(output_dir),
        chosen_model_id=chosen.model_id,
        chosen_model_name=chosen.display_name,
        report_markdown_path=str(md_path),
        report_html_path=str(html_path),
        model_bundle_path=chosen.artifact_path,
        chart_paths=chart_paths,
    )


def _render_html_report(
    run_id: str,
    generated_at: str,
    profile: DatasetProfile,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
    results: list[TrainingResult],
    chosen: TrainingResult,
    approvals: list[ApprovalRecord],
    executive_summary: str,
    cleaning_summary: dict | None,
    chart_b64: dict[str, str],
) -> str:
    esc = html.escape
    if framing.task_type == TaskType.CLASSIFICATION:
        headers = ["Rank", "Model", "CV F1", "Accuracy", "F1 Weighted", "ROC-AUC", "Time (s)", "Status"]
        rows_html = []
        for idx, r in enumerate(results, start=1):
            is_champ = r.model_id == chosen.model_id
            row_cls = " class='champion'" if is_champ else ""
            if r.error:
                rows_html.append(
                    f"<tr><td>{idx}</td><td>{esc(r.display_name)}</td><td colspan='5'>Error: {esc(r.error)}</td><td>Failed</td></tr>"
                )
            else:
                cv_s = f"{r.cv_score_mean:.4f} ± {r.cv_score_std:.4f}" if r.cv_score_mean is not None else "-"
                auc_s = f"{r.metrics['roc_auc']:.4f}" if "roc_auc" in r.metrics else "-"
                status = "Champion" if is_champ else "Trained"
                rows_html.append(
                    f"<tr{row_cls}><td>{idx}</td><td>{esc(r.display_name)}</td><td>{cv_s}</td>"
                    f"<td>{r.metrics.get('accuracy', 0):.4f}</td><td>{r.metrics.get('f1_weighted', 0):.4f}</td>"
                    f"<td>{auc_s}</td><td>{r.train_time_sec:.2f}</td><td><span class='badge'>{status}</span></td></tr>"
                )
    else:
        headers = ["Rank", "Model", "CV R²", "Test R²", "RMSE", "MAE", "Time (s)", "Status"]
        rows_html = []
        for idx, r in enumerate(results, start=1):
            is_champ = r.model_id == chosen.model_id
            row_cls = " class='champion'" if is_champ else ""
            if r.error:
                rows_html.append(
                    f"<tr><td>{idx}</td><td>{esc(r.display_name)}</td><td colspan='5'>Error: {esc(r.error)}</td><td>Failed</td></tr>"
                )
            else:
                cv_s = f"{r.cv_score_mean:.4f} ± {r.cv_score_std:.4f}" if r.cv_score_mean is not None else "-"
                status = "Champion" if is_champ else "Trained"
                rows_html.append(
                    f"<tr{row_cls}><td>{idx}</td><td>{esc(r.display_name)}</td><td>{cv_s}</td>"
                    f"<td>{r.metrics.get('r2', 0):.4f}</td><td>{r.metrics.get('rmse', 0):.4f}</td>"
                    f"<td>{r.metrics.get('mae', 0):.4f}</td><td>{r.train_time_sec:.2f}</td><td><span class='badge'>{status}</span></td></tr>"
                )

    charts_html = []
    for key, b64_str in chart_b64.items():
        title = esc(key.replace("_", " ").title())
        charts_html.append(
            f"<div class='card'><h3>{title}</h3>"
            f"<img src='data:image/png;base64,{b64_str}' alt='{title}' /></div>"
        )

    approvals_html = []
    for rec in approvals:
        changes = esc("; ".join(rec.changes_summary)) if rec.changes_summary else "None"
        note = esc(rec.reviewer_note or "-")
        approvals_html.append(
            f"<tr><td>{esc(rec.timestamp_utc)}</td><td>{esc(rec.gate)}</td>"
            f"<td><code>{esc(rec.decision)}</code></td><td>{note}</td><td>{changes}</td></tr>"
        )

    warnings_html = "".join(f"<li>{esc(w)}</li>" for w in profile.warnings[:15])
    clean_note = ""
    if cleaning_summary:
        clean_note = (
            f"<li><strong>Cleaned Split:</strong> {cleaning_summary.get('clean_rows')} rows "
            f"(train={cleaning_summary.get('train_rows')}, test={cleaning_summary.get('test_rows')}, "
            f"features={cleaning_summary.get('transformed_features')})</li>"
        )

    th_html = "".join(f"<th>{esc(h)}</th>" for h in headers)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ADSA Report — {esc(profile.dataset_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.55; }}
  .container {{ max-width: 1080px; margin: 32px auto; padding: 0 20px; }}
  .header {{ background: linear-gradient(135deg, #0f172a, #1e3a8a); color: white; padding: 28px 32px; border-radius: 14px; margin-bottom: 24px; }}
  .header h1 {{ margin: 0 0 8px 0; font-size: 1.75rem; }}
  .meta {{ font-size: 0.92rem; opacity: 0.9; }}
  .card {{ background: white; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 18px; }}
  .kpi .label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  tr.champion {{ background: #eff6ff; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #dbeafe; color: #1d4ed8; font-size: 0.8rem; }}
  img {{ max-width: 100%; height: auto; border-radius: 8px; }}
  code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 0.88em; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>Autonomous Data Science Assistant Report</h1>
    <div class="meta">Dataset: <strong>{esc(profile.dataset_name)}</strong> &middot; Run ID: <code>{esc(run_id)}</code> &middot; {esc(generated_at)}</div>
  </div>

  <div class="grid">
    <div class="kpi"><div class="label">Task &amp; Target</div><div class="val">{esc(framing.task_type.value.title())} &rarr; {esc(framing.target_column)}</div></div>
    <div class="kpi"><div class="label">Dataset Shape</div><div class="val">{profile.n_rows} &times; {profile.n_cols}</div></div>
    <div class="kpi"><div class="label">Champion Model</div><div class="val">{esc(chosen.display_name)}</div></div>
    <div class="kpi"><div class="label">{esc(chosen.primary_metric_name.upper())}</div><div class="val">{chosen.primary_metric_value:.4f}</div></div>
  </div>

  <div class="card">
    <h2>1. Executive Summary</h2>
    <p>{esc(executive_summary)}</p>
  </div>

  <div class="card">
    <h2>2. Dataset Inspection &amp; Warnings</h2>
    <ul>
      <li><strong>Duplicates:</strong> {profile.duplicate_rows} rows</li>
      <li><strong>Memory:</strong> {profile.memory_mb:.3f} MB</li>
      {warnings_html if warnings_html else "<li>No major data quality warnings triggered.</li>"}
    </ul>
  </div>

  <div class="card">
    <h2>3. Approved Preprocessing Plan</h2>
    <ul>
      <li><strong>Dropped Columns:</strong> <code>{esc(str(plan.drop_columns))}</code></li>
      <li><strong>Numeric ({len(plan.numeric_columns)}):</strong> impute=<code>{esc(plan.numeric_impute.value)}</code>, outliers=<code>{esc(plan.outlier_strategy.value)}</code>, scaling=<code>{esc(plan.scaling.value)}</code></li>
      <li><strong>Categorical ({len(plan.categorical_columns)}):</strong> impute=<code>{esc(plan.categorical_impute.value)}</code>, encoding=<code>{esc(plan.categorical_encoding.value)}</code></li>
      <li><strong>Validation:</strong> test_size={plan.test_size:.0%}, cv_folds={plan.cv_folds}, class_weight={plan.use_class_weight}</li>
      {clean_note}
    </ul>
  </div>

  <div class="card">
    <h2>4. Candidate Model Leaderboard</h2>
    <table>
      <thead><tr>{th_html}</tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>

  {''.join(charts_html)}

  <div class="card">
    <h2>5. Human Approval Audit Trail</h2>
    <table>
      <thead><tr><th>Timestamp (UTC)</th><th>Gate</th><th>Decision</th><th>Reviewer Note</th><th>Changes</th></tr></thead>
      <tbody>{''.join(approvals_html) if approvals_html else "<tr><td colspan='5'>None</td></tr>"}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
