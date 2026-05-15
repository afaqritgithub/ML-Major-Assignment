from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split, validation_curve
from sklearn.pipeline import Pipeline

from .preprocessing import make_overfit_preprocessor, make_preprocessor, make_underfit_preprocessor
from .reporting import plot_comparative_summary, write_comparative_report, write_dataset_report
from .resampling import resample_training_data

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*'penalty' was deprecated.*")
warnings.filterwarnings("ignore", message=".*Inconsistent values: penalty=l1.*")

REGULARIZERS = ["l1", "l2", "elasticnet"]
IMBALANCE_STRATEGIES = ["none", "smote", "random_oversample", "random_undersample", "class_weight"]


@dataclass
class ExperimentSettings:
    random_state: int = 42
    test_size: float = 0.2
    n_splits: int = 5


def run_all_experiments(bundles, output_dir: str | Path, settings: ExperimentSettings) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparative_rows: list[dict[str, object]] = []
    imbalance_summary_rows: list[dict[str, object]] = []

    for bundle in bundles:
        dataset_dir = output_dir / bundle.name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        result_row, interaction_rows = run_dataset_experiments(bundle=bundle, dataset_dir=dataset_dir, settings=settings)
        comparative_rows.append(result_row)
        imbalance_summary_rows.extend(interaction_rows)

    comparative_df = pd.DataFrame(comparative_rows)
    imbalance_summary_df = pd.DataFrame(imbalance_summary_rows)
    comparative_df.to_csv(output_dir / "comparative_summary.csv", index=False)
    imbalance_summary_df.to_csv(output_dir / "imbalance_interaction_summary.csv", index=False)
    plot_comparative_summary(output_dir=output_dir, comparative_df=comparative_df)
    write_comparative_report(output_dir=output_dir, comparative_df=comparative_df, imbalance_summary_df=imbalance_summary_df)


def run_dataset_experiments(bundle, dataset_dir: Path, settings: ExperimentSettings):
    X_train, X_test, y_train, y_test = train_test_split(
        bundle.X,
        bundle.y,
        test_size=settings.test_size,
        stratify=bundle.y,
        random_state=settings.random_state
    )

    pd.DataFrame(
        [
            {
                "dataset": bundle.name,
                "samples": int(bundle.X.shape[0]),
                "features": int(bundle.X.shape[1]),
                "positive_count": int(bundle.y.sum()),
                "negative_count": int(len(bundle.y) - bundle.y.sum()),
                "positive_ratio": float(bundle.y.mean()),
                "feature_type": bundle.feature_type,
                "sequence_layout": bundle.sequence_layout,
                "n_channels": bundle.n_channels,
                "timesteps": bundle.timesteps,
                "source_url": bundle.source_url,
                "notes": bundle.notes,
                "mapping": bundle.metadata.get("positive_mapping", "")
            }
        ]
    ).to_csv(dataset_dir / "dataset_summary.csv", index=False)

    baseline_df = run_baseline_study(bundle, X_train, X_test, y_train, y_test, settings)
    baseline_df.to_csv(dataset_dir / "baseline_metrics.csv", index=False)
    best_pipeline = str(baseline_df.sort_values(["pr_auc", "f1"], ascending=False).iloc[0]["pipeline"])
    plot_pipeline_comparison(dataset_dir, baseline_df, bundle.name)

    regularization_df, best_hyperparams = run_regularization_study(
        bundle=bundle,
        best_pipeline=best_pipeline,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        settings=settings
    )
    regularization_df.to_csv(dataset_dir / "regularization_study.csv", index=False)
    plot_regularization_comparison(dataset_dir, regularization_df, bundle.name)

    imbalance_df, interaction_rows = run_imbalance_study(
        bundle=bundle,
        best_pipeline=best_pipeline,
        best_hyperparams=best_hyperparams,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        settings=settings
    )
    imbalance_df.to_csv(dataset_dir / "imbalance_study.csv", index=False)
    plot_imbalance_tradeoff(dataset_dir, imbalance_df, bundle.name)

    plot_validation_curve(bundle, dataset_dir, settings, scenario="underfit")
    plot_validation_curve(bundle, dataset_dir, settings, scenario="overfit")
    plot_learning_curve(bundle, dataset_dir, settings, scenario="underfit")
    plot_learning_curve(bundle, dataset_dir, settings, scenario="overfit")

    write_dataset_report(dataset_dir, bundle.name, baseline_df, regularization_df, imbalance_df)

    best_reg_row = regularization_df.sort_values(["cv_pr_auc_mean", "pr_auc"], ascending=False).iloc[0]
    return (
        {
            "dataset": bundle.name,
            "best_pipeline": best_pipeline,
            "best_regularizer": str(best_reg_row["regularization"]),
            "baseline_pr_auc": float(baseline_df["pr_auc"].max()),
            "baseline_f1": float(baseline_df["f1"].max()),
            "best_cv_pr_auc": float(best_reg_row["cv_pr_auc_mean"]),
            "best_cv_f1": float(best_reg_row["cv_f1_mean"]),
            "positive_ratio": float(bundle.y.mean())
        },
        interaction_rows
    )


def run_baseline_study(bundle, X_train, X_test, y_train, y_test, settings: ExperimentSettings) -> pd.DataFrame:
    rows = []
    for pipeline_name in ["pipeline_a", "pipeline_b"]:
        rows.append(
            evaluate_configuration(
                bundle=bundle,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                pipeline_name=pipeline_name,
                reg_type="l2",
                imbalance_strategy="none",
                hyperparams={"C": 1.0},
                settings=settings
            )
        )
    return pd.DataFrame(rows).sort_values(["pr_auc", "f1"], ascending=False)


def run_regularization_study(bundle, best_pipeline: str, X_train, X_test, y_train, y_test, settings: ExperimentSettings):
    rows = []
    best_hyperparams: dict[str, dict[str, float]] = {}
    for reg_type in REGULARIZERS:
        search_result = search_best_hyperparameters(bundle, X_train, y_train, best_pipeline, reg_type, "none", settings)
        best_hyperparams[reg_type] = search_result["hyperparams"]
        test_row = evaluate_configuration(
            bundle=bundle,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            pipeline_name=best_pipeline,
            reg_type=reg_type,
            imbalance_strategy="none",
            hyperparams=search_result["hyperparams"],
            settings=settings
        )
        rows.append(
            {
                **test_row,
                "best_hyperparameters": json.dumps(search_result["hyperparams"], sort_keys=True),
                "cv_accuracy_mean": search_result["cv_accuracy_mean"],
                "cv_accuracy_std": search_result["cv_accuracy_std"],
                "cv_f1_mean": search_result["cv_f1_mean"],
                "cv_f1_std": search_result["cv_f1_std"],
                "cv_pr_auc_mean": search_result["cv_pr_auc_mean"],
                "cv_pr_auc_std": search_result["cv_pr_auc_std"],
                "cv_sparsity_mean": search_result["cv_sparsity_mean"],
                "cv_sparsity_std": search_result["cv_sparsity_std"]
            }
        )
    return pd.DataFrame(rows).sort_values(["cv_pr_auc_mean", "pr_auc"], ascending=False), best_hyperparams


def run_imbalance_study(bundle, best_pipeline: str, best_hyperparams, X_train, X_test, y_train, y_test, settings: ExperimentSettings):
    rows = []
    base_lookup = {}
    for reg_type in REGULARIZERS:
        hyperparams = best_hyperparams[reg_type]
        for strategy in IMBALANCE_STRATEGIES:
            row = evaluate_configuration(
                bundle=bundle,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                pipeline_name=best_pipeline,
                reg_type=reg_type,
                imbalance_strategy=strategy,
                hyperparams=hyperparams,
                settings=settings
            )
            row["best_hyperparameters"] = json.dumps(hyperparams, sort_keys=True)
            rows.append(row)
            if strategy == "none":
                base_lookup[reg_type] = row

    df = pd.DataFrame(rows)
    df["recall_gain_vs_none"] = [
        float(row["recall"] - base_lookup[row["regularization"]]["recall"])
        for _, row in df.iterrows()
    ]
    df = df.sort_values(["recall", "pr_auc"], ascending=False)

    interaction_rows = []
    for reg_type in REGULARIZERS:
        subset = df[df["regularization"] == reg_type]
        best_row = subset.sort_values(["recall_gain_vs_none", "pr_auc"], ascending=False).iloc[0]
        interaction_rows.append(
            {
                "dataset": bundle.name,
                "regularization": reg_type,
                "imbalance_strategy": best_row["imbalance_strategy"],
                "recall_gain_vs_none": float(best_row["recall_gain_vs_none"]),
                "precision": float(best_row["precision"]),
                "recall": float(best_row["recall"]),
                "f1": float(best_row["f1"]),
                "pr_auc": float(best_row["pr_auc"])
            }
        )
    return df, interaction_rows


def search_best_hyperparameters(bundle, X, y, pipeline_name: str, reg_type: str, imbalance_strategy: str, settings: ExperimentSettings):
    best_result = None
    for hyperparams in hyperparameter_grid(reg_type):
        result = cross_validate_configuration(
            bundle=bundle,
            X=X,
            y=y,
            pipeline_name=pipeline_name,
            reg_type=reg_type,
            imbalance_strategy=imbalance_strategy,
            hyperparams=hyperparams,
            settings=settings
        )
        candidate = {"hyperparams": hyperparams, **result}
        if best_result is None:
            best_result = candidate
            continue
        candidate_key = (candidate["cv_pr_auc_mean"], candidate["cv_f1_mean"], -candidate["cv_pr_auc_std"])
        best_key = (best_result["cv_pr_auc_mean"], best_result["cv_f1_mean"], -best_result["cv_pr_auc_std"])
        if candidate_key > best_key:
            best_result = candidate
    return best_result


def hyperparameter_grid(reg_type: str) -> list[dict[str, float]]:
    c_values = [0.01, 0.1, 1.0, 10.0]
    if reg_type in {"l1", "l2"}:
        return [{"C": c_value} for c_value in c_values]
    if reg_type == "elasticnet":
        return [{"C": c_value, "l1_ratio": l1_ratio} for c_value in c_values for l1_ratio in [0.2, 0.5, 0.8]]
    raise ValueError(f"Unsupported regularization type: {reg_type}")


def evaluate_configuration(bundle, X_train, X_test, y_train, y_test, pipeline_name: str, reg_type: str, imbalance_strategy: str, hyperparams: dict[str, float], settings: ExperimentSettings) -> dict[str, object]:
    X_fit, y_fit = resample_training_data(X_train, y_train, imbalance_strategy, settings.random_state)
    class_weight = "balanced" if imbalance_strategy == "class_weight" else None
    estimator = make_estimator(bundle, pipeline_name, reg_type, hyperparams, class_weight, settings)
    estimator.fit(X_fit, y_fit)
    y_score = estimator.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    transformed_features = estimator.named_steps["preprocess"].transform(X_fit[: min(32, len(X_fit))])
    return {
        "dataset": bundle.name,
        "pipeline": pipeline_name,
        "regularization": reg_type,
        "imbalance_strategy": imbalance_strategy,
        "train_samples": int(len(y_fit)),
        "test_samples": int(len(y_test)),
        "train_positive_ratio": float(y_fit.mean()),
        "test_positive_ratio": float(y_test.mean()),
        "feature_count_after_preprocessing": int(transformed_features.shape[1]),
        "sparsity": coefficient_sparsity(estimator),
        **classification_metrics(y_test, y_pred, y_score)
    }


def cross_validate_configuration(bundle, X, y, pipeline_name: str, reg_type: str, imbalance_strategy: str, hyperparams: dict[str, float], settings: ExperimentSettings) -> dict[str, float]:
    skf = StratifiedKFold(n_splits=settings.n_splits, shuffle=True, random_state=settings.random_state)
    fold_accuracy = []
    fold_f1 = []
    fold_pr_auc = []
    fold_sparsity = []
    for train_idx, val_idx in skf.split(X, y):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        X_fit, y_fit = resample_training_data(X_train_fold, y_train_fold, imbalance_strategy, settings.random_state)
        class_weight = "balanced" if imbalance_strategy == "class_weight" else None
        estimator = make_estimator(bundle, pipeline_name, reg_type, hyperparams, class_weight, settings)
        estimator.fit(X_fit, y_fit)
        y_score = estimator.predict_proba(X_val_fold)[:, 1]
        y_pred = (y_score >= 0.5).astype(int)
        fold_accuracy.append(accuracy_score(y_val_fold, y_pred))
        fold_f1.append(f1_score(y_val_fold, y_pred, zero_division=0))
        fold_pr_auc.append(average_precision_score(y_val_fold, y_score))
        fold_sparsity.append(coefficient_sparsity(estimator))
    return {
        "cv_accuracy_mean": float(np.mean(fold_accuracy)),
        "cv_accuracy_std": float(np.std(fold_accuracy)),
        "cv_f1_mean": float(np.mean(fold_f1)),
        "cv_f1_std": float(np.std(fold_f1)),
        "cv_pr_auc_mean": float(np.mean(fold_pr_auc)),
        "cv_pr_auc_std": float(np.std(fold_pr_auc)),
        "cv_sparsity_mean": float(np.mean(fold_sparsity)),
        "cv_sparsity_std": float(np.std(fold_sparsity))
    }


def classification_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score))
    }


def make_estimator(bundle, pipeline_name: str, reg_type: str, hyperparams: dict[str, float], class_weight, settings: ExperimentSettings) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(bundle, pipeline_name)),
            ("logreg", make_logistic_model(reg_type, hyperparams, class_weight, settings))
        ]
    )


def make_logistic_model(reg_type: str, hyperparams: dict[str, float], class_weight, settings: ExperimentSettings) -> LogisticRegression:
    c_value = float(hyperparams.get("C", 1.0))
    if reg_type == "none":
        return LogisticRegression(C=1e12, solver="lbfgs", max_iter=5000, class_weight=class_weight)
    if reg_type == "l1":
        return LogisticRegression(penalty="l1", C=c_value, solver="saga", max_iter=5000, class_weight=class_weight, random_state=settings.random_state)
    if reg_type == "l2":
        return LogisticRegression(C=c_value, solver="lbfgs", max_iter=5000, class_weight=class_weight)
    if reg_type == "elasticnet":
        return LogisticRegression(
            penalty="elasticnet",
            C=c_value,
            l1_ratio=float(hyperparams.get("l1_ratio", 0.5)),
            solver="saga",
            max_iter=5000,
            class_weight=class_weight,
            random_state=settings.random_state
        )
    raise ValueError(f"Unsupported regularization type: {reg_type}")


def coefficient_sparsity(estimator: Pipeline) -> float:
    return float(np.mean(np.isclose(estimator.named_steps["logreg"].coef_, 0.0, atol=1e-8)))


def plot_pipeline_comparison(dataset_dir: Path, baseline_df: pd.DataFrame, dataset_name: str) -> None:
    plt.figure(figsize=(7, 4.5))
    plt.bar(baseline_df["pipeline"], baseline_df["pr_auc"])
    plt.ylabel("PR-AUC")
    plt.xlabel("Pipeline")
    plt.title(f"{dataset_name}: Pipeline Comparison")
    plt.tight_layout()
    plt.savefig(dataset_dir / "pipeline_comparison.png", dpi=160)
    plt.close()


def plot_regularization_comparison(dataset_dir: Path, regularization_df: pd.DataFrame, dataset_name: str) -> None:
    plt.figure(figsize=(7, 4.5))
    plt.bar(regularization_df["regularization"], regularization_df["cv_pr_auc_mean"])
    plt.ylabel("Cross-Validated PR-AUC")
    plt.xlabel("Regularizer")
    plt.title(f"{dataset_name}: Regularization Comparison")
    plt.tight_layout()
    plt.savefig(dataset_dir / "regularization_comparison.png", dpi=160)
    plt.close()


def plot_imbalance_tradeoff(dataset_dir: Path, imbalance_df: pd.DataFrame, dataset_name: str) -> None:
    labels = imbalance_df["regularization"] + " + " + imbalance_df["imbalance_strategy"]
    plt.figure(figsize=(10, 5))
    plt.scatter(imbalance_df["recall"], imbalance_df["precision"], s=60)
    for idx, label in enumerate(labels):
        plt.annotate(label, (imbalance_df.iloc[idx]["recall"], imbalance_df.iloc[idx]["precision"]), fontsize=7)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{dataset_name}: Precision-Recall Tradeoff by Imbalance Strategy")
    plt.tight_layout()
    plt.savefig(dataset_dir / "imbalance_tradeoff.png", dpi=160)
    plt.close()


def plot_validation_curve(bundle, dataset_dir: Path, settings: ExperimentSettings, scenario: str) -> None:
    if scenario == "underfit":
        estimator = Pipeline([("preprocess", make_underfit_preprocessor(bundle)), ("logreg", LogisticRegression(C=0.01, solver="lbfgs", max_iter=5000))])
        param_name = "logreg__C"
        param_range = np.logspace(-4, 0, 6)
        filename = "validation_curve_underfit"
        xlabel = "C (smaller means stronger regularization)"
    elif scenario == "overfit":
        estimator = Pipeline([("preprocess", make_overfit_preprocessor(bundle)), ("logreg", make_logistic_model("none", {}, None, settings))])
        param_name = "preprocess__poly__degree"
        param_range = np.array([1, 2, 3])
        filename = "validation_curve_overfit"
        xlabel = "Polynomial degree"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    train_scores, val_scores = validation_curve(estimator, bundle.X, bundle.y, param_name=param_name, param_range=param_range, cv=settings.n_splits, scoring="f1", n_jobs=None)
    pd.DataFrame(
        {
            "param_value": param_range,
            "train_mean": train_scores.mean(axis=1),
            "train_std": train_scores.std(axis=1),
            "validation_mean": val_scores.mean(axis=1),
            "validation_std": val_scores.std(axis=1)
        }
    ).to_csv(dataset_dir / f"{filename}.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(param_range, train_scores.mean(axis=1), marker="o", label="Train F1")
    plt.plot(param_range, val_scores.mean(axis=1), marker="s", label="Validation F1")
    if scenario == "underfit":
        plt.xscale("log")
    plt.xlabel(xlabel)
    plt.ylabel("F1 score")
    plt.title(f"{bundle.name}: {scenario.title()} validation curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dataset_dir / f"{filename}.png", dpi=160)
    plt.close()


def plot_learning_curve(bundle, dataset_dir: Path, settings: ExperimentSettings, scenario: str) -> None:
    if scenario == "underfit":
        estimator = Pipeline([("preprocess", make_underfit_preprocessor(bundle)), ("logreg", LogisticRegression(C=0.01, solver="lbfgs", max_iter=5000))])
        filename = "learning_curve_underfit"
    elif scenario == "overfit":
        estimator = Pipeline([("preprocess", make_overfit_preprocessor(bundle)), ("logreg", make_logistic_model("none", {}, None, settings))])
        filename = "learning_curve_overfit"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        bundle.X,
        bundle.y,
        train_sizes=np.linspace(0.2, 1.0, 5),
        cv=settings.n_splits,
        scoring="f1",
        n_jobs=None,
        shuffle=True,
        random_state=settings.random_state
    )
    pd.DataFrame(
        {
            "train_size": train_sizes,
            "train_mean": train_scores.mean(axis=1),
            "train_std": train_scores.std(axis=1),
            "validation_mean": val_scores.mean(axis=1),
            "validation_std": val_scores.std(axis=1)
        }
    ).to_csv(dataset_dir / f"{filename}.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(train_sizes, train_scores.mean(axis=1), marker="o", label="Train F1")
    plt.plot(train_sizes, val_scores.mean(axis=1), marker="s", label="Validation F1")
    plt.xlabel("Training examples")
    plt.ylabel("F1 score")
    plt.title(f"{bundle.name}: {scenario.title()} learning curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dataset_dir / f"{filename}.png", dpi=160)
    plt.close()
