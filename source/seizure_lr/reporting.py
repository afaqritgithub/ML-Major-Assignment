from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def write_dataset_report(
    dataset_dir: str | Path,
    dataset_name: str,
    baseline_df: pd.DataFrame,
    regularization_df: pd.DataFrame,
    imbalance_df: pd.DataFrame
) -> None:
    dataset_dir = Path(dataset_dir)
    best_pipeline_row = baseline_df.sort_values(["pr_auc", "f1"], ascending=False).iloc[0]
    best_regularization_row = regularization_df.sort_values(["cv_pr_auc_mean", "pr_auc"], ascending=False).iloc[0]
    best_recall_row = imbalance_df.sort_values(["recall", "pr_auc"], ascending=False).iloc[0]
    best_precision_row = imbalance_df.sort_values(["precision", "pr_auc"], ascending=False).iloc[0]

    delta = float(baseline_df["pr_auc"].max() - baseline_df["pr_auc"].min())
    order_effect = "meaningful" if delta >= 0.03 else "small"

    lines = [
        f"# {dataset_name} Analysis",
        "",
        "## Baseline Result",
        "",
        f"- Best preprocessing pipeline: `{best_pipeline_row['pipeline']}`",
        f"- Best baseline PR-AUC: {best_pipeline_row['pr_auc']:.4f}",
        f"- Best baseline F1: {best_pipeline_row['f1']:.4f}",
        f"- Preprocessing-order effect on PR-AUC: {delta:.4f} ({order_effect})",
        "",
        "## Regularization Result",
        "",
        f"- Best regularizer: `{best_regularization_row['regularization']}`",
        f"- Best cross-validated PR-AUC: {best_regularization_row['cv_pr_auc_mean']:.4f} +/- {best_regularization_row['cv_pr_auc_std']:.4f}",
        f"- Test PR-AUC: {best_regularization_row['pr_auc']:.4f}",
        f"- Coefficient sparsity: {best_regularization_row['sparsity']:.4f}",
        "",
        "## Imbalance Result",
        "",
        f"- Highest recall came from `{best_recall_row['imbalance_strategy']}` with `{best_recall_row['regularization']}`",
        f"- Recall / Precision / PR-AUC: {best_recall_row['recall']:.4f} / {best_recall_row['precision']:.4f} / {best_recall_row['pr_auc']:.4f}",
        f"- Highest precision came from `{best_precision_row['imbalance_strategy']}` with `{best_precision_row['regularization']}`",
        f"- Recall / Precision / PR-AUC: {best_precision_row['recall']:.4f} / {best_precision_row['precision']:.4f} / {best_precision_row['pr_auc']:.4f}",
        "",
        "## Interpretation",
        "",
        "- If the best pipeline differs from other datasets, preprocessing order is not universally optimal.",
        "- If the highest-recall imbalance strategy sacrifices a lot of precision, say that the method improved sensitivity at the cost of false positives.",
        "- Use the sparsity score to explain whether L1 or Elastic Net acted as implicit feature selection."
    ]

    (dataset_dir / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_comparative_report(output_dir: str | Path, comparative_df: pd.DataFrame, imbalance_summary_df: pd.DataFrame) -> None:
    output_dir = Path(output_dir)
    pipeline_winners = comparative_df["best_pipeline"].value_counts()
    regularizer_winners = comparative_df["best_regularizer"].value_counts()
    best_overall_regularizer = regularizer_winners.index[0]
    elasticnet_consistent = bool((comparative_df["best_regularizer"] == "elasticnet").all())
    preprocessing_changes = comparative_df["best_pipeline"].nunique() > 1

    best_recall_rows = imbalance_summary_df.sort_values(["recall_gain_vs_none", "pr_auc"], ascending=False)
    top_interaction = best_recall_rows.iloc[0]

    lines = [
        "# Comparative Analysis",
        "",
        "## Q1. Does preprocessing order affect results?",
        "",
        (
            "Yes. Different datasets selected different best pipelines, which means preprocessing order changed model quality."
            if preprocessing_changes
            else "Only slightly. The same pipeline won on every dataset, so preprocessing order was not a major differentiator here."
        ),
        "",
        "## Q2. Which regularisation generalises best across datasets?",
        "",
        f"`{best_overall_regularizer}` was the most stable winner across datasets based on cross-validated PR-AUC.",
        "",
        "## Q3. Does Elastic Net consistently outperform L1/L2?",
        "",
        (
            "Yes. Elastic Net was the best regularizer on every dataset in this run."
            if elasticnet_consistent
            else "No. Elastic Net did not dominate every dataset, so it should not be claimed as universally best."
        ),
        "",
        "## Q4. How does imbalance handling interact with regularisation?",
        "",
        (
            f"The strongest recall boost came from `{top_interaction['imbalance_strategy']}` with `{top_interaction['regularization']}`, "
            f"improving recall by {top_interaction['recall_gain_vs_none']:.4f} relative to the no-balancing baseline."
        ),
        "",
        "## Winner Counts",
        "",
        f"- Pipeline winners: {pipeline_winners.to_dict()}",
        f"- Regularizer winners: {regularizer_winners.to_dict()}",
        "",
        "## Writing Guidance",
        "",
        "- Use the per-dataset analysis reports to support each claim with dataset-specific evidence.",
        "- If recall rises while precision drops, explicitly describe that as a precision-recall tradeoff instead of a pure improvement.",
        "- Mention whether the best regularizer also had low fold-to-fold variance when discussing generalization."
    ]
    (output_dir / "comparative_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def plot_comparative_summary(output_dir: str | Path, comparative_df: pd.DataFrame) -> None:
    output_dir = Path(output_dir)

    plt.figure(figsize=(8, 4.8))
    plt.bar(comparative_df["dataset"], comparative_df["baseline_pr_auc"])
    plt.ylabel("Baseline PR-AUC")
    plt.xlabel("Dataset")
    plt.title("Baseline PR-AUC Across Datasets")
    plt.tight_layout()
    plt.savefig(output_dir / "baseline_pr_auc_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.bar(comparative_df["dataset"], comparative_df["positive_ratio"])
    plt.ylabel("Positive Class Ratio")
    plt.xlabel("Dataset")
    plt.title("Dataset Imbalance Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_imbalance_comparison.png", dpi=160)
    plt.close()
