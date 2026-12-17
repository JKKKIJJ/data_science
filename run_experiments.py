"""Run the grouped UCI HAR classification and feature ablation experiments."""

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

from joblib import parallel_config
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from har_data import ACTIVITIES, SEED, group_folds, load_and_validate
from har_figures import describe_correlations, describe_features, describe_pca, plot_confusion, plot_distribution


MODELS = {
    "dummy": (DummyClassifier(strategy="most_frequent"), {}),
    "logistic_regression": (LogisticRegression(max_iter=5000, random_state=SEED), {"C": [0.1, 1, 10]}),
    "rbf_svm": (
        SVC(kernel="rbf", cache_size=192),
        {"C": [1, 10, 100], "gamma": ["scale", 0.001, 0.01]},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
        {"max_depth": [12, None], "min_samples_leaf": [1, 3]},
    ),
}


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", labels=ACTIVITIES, zero_division=0)


MACRO_F1 = make_scorer(macro_f1)


class PearsonSelector(TransformerMixin, BaseEstimator):
    """Keep the highest ANOVA-ranked feature in each redundant neighborhood."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        with warnings.catch_warnings():
            # An activity-perfect feature can produce an infinite F statistic.
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.feature_selection")
            scores, _ = f_classif(X, y)
        scores = np.where(np.isnan(scores), -np.inf, scores)
        correlations = np.atleast_2d(np.corrcoef(X, rowvar=False))
        ranked = np.argsort(-scores, kind="stable")
        selected = []
        blocked_by = {}
        for position in ranked:
            blockers = [index for index in selected if abs(correlations[position, index]) >= self.threshold]
            if blockers:
                blocking_feature = max(blockers, key=lambda index: abs(correlations[position, index]))
                blocked_by[position] = (blocking_feature, correlations[position, blocking_feature])
            else:
                selected.append(position)
        self.retained_ = np.array(sorted(selected), dtype=int)
        self.ranked_ = ranked
        self.scores_ = scores
        self.blocked_by_ = blocked_by
        return self

    def transform(self, X):
        check_is_fitted(self, "retained_")
        return X[:, self.retained_]

    def get_support(self):
        check_is_fitted(self, "retained_")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.retained_] = True
        return mask


@dataclass
class FittedExperiment:
    experiment: str
    condition: str
    model: str
    columns: list[str]
    search: GridSearchCV
    reused_from_e1: bool = False


def fit_condition(experiment, condition, model, columns, train, folds, jobs, smoke, reduction=None):
    estimator, grid = MODELS[model]
    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("constant", VarianceThreshold()),
    ]
    if reduction == "pearson":
        steps.append(("pearson", PearsonSelector()))
    if model in {"logistic_regression", "rbf_svm"} or reduction in {"pca_90", "pca_95"}:
        steps.append(("scale", StandardScaler()))
    if reduction in {"pca_90", "pca_95"}:
        variance = 0.9 if reduction == "pca_90" else 0.95
        steps.append(("pca", PCA(n_components=variance, svd_solver="full")))
    steps.append(("classifier", estimator))
    parameters = {f"classifier__{key}": (values[:1] if smoke else values) for key, values in grid.items()}
    search = GridSearchCV(
        Pipeline(steps), parameters, scoring=MACRO_F1, cv=folds, n_jobs=jobs,
        refit=True, error_score="raise", pre_dispatch=jobs,
    )
    print(f"Fitting {experiment}/{condition} with {model} ({len(columns)} input features)", flush=True)
    search.fit(train[columns], train["Activity"])
    print(f"  grouped CV Macro-F1 = {search.best_score_:.6f}", flush=True)
    return FittedExperiment(experiment, condition, model, columns, search)


def fit_experiments(train, columns, groups, folds, jobs, smoke):
    fitted = [
        fit_condition("E1", model, model, columns, train, folds, jobs, smoke)
        for model in MODELS
    ]
    reference = max(fitted[1:], key=lambda run: run.search.best_score_)
    fitted.append(replace(reference, experiment="E2", condition="all_features", reused_from_e1=True))
    for condition in ("pearson", "pca_90", "pca_95"):
        fitted.append(
            fit_condition("E2", condition, reference.model, columns, train, folds, jobs, smoke, condition)
        )

    for condition, included in (
        ("accelerometer", ("accelerometer",)),
        ("gyroscope", ("gyroscope",)),
        ("accelerometer_gyroscope", ("accelerometer", "gyroscope")),
    ):
        selected = groups.loc[groups["sensor_group"].isin(included), "feature"].tolist()
        fitted.append(fit_condition("E3", condition, reference.model, selected, train, folds, jobs, smoke))
    fitted.append(
        replace(reference, experiment="E3", condition="accelerometer_gyroscope_angle", reused_from_e1=True)
    )
    return fitted, reference


def clean_params(params):
    return {key.removeprefix("classifier__"): value for key, value in params.items()}


def tuning_scores(fitted):
    rows = []
    for run in fitted:
        scores = run.search.cv_results_
        for candidate, params in enumerate(scores["params"]):
            row = {
                "experiment": run.experiment,
                "condition": run.condition,
                "model": run.model,
                "reused_from_e1": run.reused_from_e1,
                "params": json.dumps(clean_params(params), sort_keys=True),
                "cv_macro_f1_mean": float(scores["mean_test_score"][candidate]),
                "cv_macro_f1_std": float(scores["std_test_score"][candidate]),
                "rank": int(scores["rank_test_score"][candidate]),
                "selected": candidate == run.search.best_index_,
            }
            for fold in range(5):
                row[f"fold_{fold + 1}_macro_f1"] = float(scores[f"split{fold}_test_score"][candidate])
            rows.append(row)
    return pd.DataFrame(rows)


def output_dimension(run):
    steps = run.search.best_estimator_.named_steps
    if "pca" in steps:
        return int(steps["pca"].n_components_)
    if "pearson" in steps:
        return int(steps["pearson"].get_support().sum())
    return int(steps["constant"].get_support().sum())


def pearson_feature_table(run):
    steps = run.search.best_estimator_.named_steps
    names = np.array(run.columns)
    nonconstant = steps["constant"].get_support()
    features = names[nonconstant]
    selector = steps["pearson"]
    rows = []
    for rank, index in enumerate(selector.ranked_, start=1):
        blocker, coefficient = selector.blocked_by_.get(index, (None, None))
        rows.append(
            {
                "feature": features[index],
                "anova_rank": rank,
                "anova_f": selector.scores_[index],
                "status": "removed_high_correlation" if blocker is not None else "retained",
                "blocking_feature": features[blocker] if blocker is not None else None,
                "pearson_r": coefficient,
            }
        )
    rows.extend(
        {"feature": name, "status": "removed_constant"}
        for name in names[~nonconstant]
    )
    return pd.DataFrame(rows)


def evaluate(fitted, reference, test):
    labels = test["Activity"].to_numpy()
    rows = []
    class_rows = []
    reference_prediction = reference.search.predict(test[reference.columns])
    for run in fitted:
        if run is reference or run.reused_from_e1:
            predicted = reference_prediction
        else:
            predicted = run.search.predict(test[run.columns])
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predicted, labels=ACTIVITIES, zero_division=0,
        )
        rows.append(
            {
                "experiment": run.experiment,
                "condition": run.condition,
                "model": run.model,
                "n_input_features": len(run.columns),
                "n_features": output_dimension(run),
                "cv_macro_f1_mean": float(run.search.best_score_),
                "cv_macro_f1_std": float(run.search.cv_results_["std_test_score"][run.search.best_index_]),
                "accuracy": float(accuracy_score(labels, predicted)),
                "macro_precision": float(precision.mean()),
                "macro_recall": float(recall.mean()),
                "macro_f1": float(f1.mean()),
                "best_params": json.dumps(clean_params(run.search.best_params_), sort_keys=True),
                "reused_from_e1": run.reused_from_e1,
            }
        )
        for activity, p, r, f, n in zip(ACTIVITIES, precision, recall, f1, support):
            class_rows.append(
                {
                    "experiment": run.experiment,
                    "condition": run.condition,
                    "model": run.model,
                    "activity": activity,
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(f),
                    "support": int(n),
                }
            )
    comparison = pd.DataFrame(rows)
    reference_f1 = comparison.loc[
        (comparison["experiment"] == "E1") & (comparison["model"] == reference.model), "macro_f1"
    ].item()
    comparison["delta_macro_f1_pp"] = 100 * (comparison["macro_f1"] - reference_f1)
    predictions = test[["subject", "Activity"]].rename(columns={"Activity": "true_activity"}).copy()
    predictions["predicted_activity"] = reference_prediction
    return comparison, pd.DataFrame(class_rows), predictions


def sensor_contributions(comparison, class_metrics):
    groups = comparison.loc[comparison["experiment"] == "E3"].set_index("condition")
    classes = class_metrics.loc[class_metrics["experiment"] == "E3"].set_index(["condition", "activity"])
    rows = []
    for added, baseline, expanded in (
        ("gyroscope", "accelerometer", "accelerometer_gyroscope"),
        ("accelerometer", "gyroscope", "accelerometer_gyroscope"),
        ("angle", "accelerometer_gyroscope", "accelerometer_gyroscope_angle"),
    ):
        for activity in ("MACRO", *ACTIVITIES):
            if activity == "MACRO":
                before, after = groups.loc[[baseline, expanded], "macro_f1"]
            else:
                before, after = classes.loc[[(baseline, activity), (expanded, activity)], "f1"]
            rows.append(
                {
                    "added_group": added,
                    "baseline_condition": baseline,
                    "expanded_condition": expanded,
                    "activity": activity,
                    "baseline_f1": float(before),
                    "expanded_f1": float(after),
                    "delta_f1_pp": 100 * float(after - before),
                }
            )
    return pd.DataFrame(rows)


def confusion_tables(predictions):
    counts = confusion_matrix(
        predictions["true_activity"], predictions["predicted_activity"], labels=ACTIVITIES,
    )
    support = counts.sum(axis=1)
    normalized = counts / support[:, np.newaxis]
    rows = []
    for true, predicted in np.ndindex(counts.shape):
        if true != predicted and counts[true, predicted] > 0:
            rows.append(
                {
                    "true_activity": ACTIVITIES[true],
                    "predicted_activity": ACTIVITIES[predicted],
                    "count": int(counts[true, predicted]),
                    "true_support": int(support[true]),
                    "error_rate": float(normalized[true, predicted]),
                }
            )
    columns = ["true_activity", "predicted_activity", "count", "true_support", "error_rate"]
    top = pd.DataFrame(rows, columns=columns).sort_values(
        ["error_rate", "count", "true_activity", "predicted_activity"],
        ascending=[False, False, True, True],
    ).head(3)
    top.insert(0, "rank", range(1, len(top) + 1))
    subjects = []
    for row in top.to_dict("records"):
        for subject, windows in predictions.groupby("subject", sort=True):
            relevant = windows.loc[windows["true_activity"] == row["true_activity"]]
            n_errors = int((relevant["predicted_activity"] == row["predicted_activity"]).sum())
            subjects.append(
                {
                    **row,
                    "subject": int(subject),
                    "subject_true_support": len(relevant),
                    "subject_error_count": n_errors,
                    "subject_error_rate": n_errors / len(relevant) if len(relevant) else None,
                }
            )
    return counts, normalized, top, pd.DataFrame(subjects)


def confusion_frame(values):
    frame = pd.DataFrame(values, columns=ACTIVITIES)
    frame.insert(0, "true_activity", ACTIVITIES)
    return frame


def run(args, directory):
    started = datetime.now(timezone.utc)
    tables = directory / "tables"
    figures = directory / "figures"
    tables.mkdir()
    figures.mkdir()
    frames, columns, sensor_groups, distribution, checks = load_and_validate(args.data_dir)
    train, test = frames["train"], frames["test"]
    folds, cv_splits = group_folds(train, columns)
    print(f"Validated {len(train)} train and {len(test)} test windows; grouped folds checked.", flush=True)

    plot_distribution(distribution, figures)
    feature_statistics = describe_features(train, figures)
    high_correlations = describe_correlations(train, columns, figures)
    pca_variance, pca_thresholds = describe_pca(train, columns, figures)
    fitted, reference = fit_experiments(train, columns, sensor_groups, folds, args.jobs, args.smoke)
    print(f"All conditions fitted; evaluating official test split with reference {reference.model}.", flush=True)
    comparison, classes, predictions = evaluate(fitted, reference, test)
    counts, normalized, top, subject_errors = confusion_tables(predictions)
    plot_confusion(counts, normalized, figures)
    contributions = sensor_contributions(comparison, classes)
    subject_metrics = [
        {
            "subject": int(subject),
            "n_windows": len(group),
            "accuracy": float(accuracy_score(group["true_activity"], group["predicted_activity"])),
            "macro_f1": float(
                f1_score(group["true_activity"], group["predicted_activity"],
                         average="macro", labels=ACTIVITIES, zero_division=0)
            ),
        }
        for subject, group in predictions.groupby("subject", sort=True)
    ]

    output = {
        "dataset_distribution": distribution,
        "cv_splits": cv_splits,
        "sensor_groups": sensor_groups,
        "feature_statistics": feature_statistics,
        "high_correlations": high_correlations,
        "pearson_selection": pearson_feature_table(next(run for run in fitted if run.condition == "pearson")),
        "pca_variance": pca_variance,
        "model_comparison": comparison.loc[comparison["experiment"] == "E1"],
        "reduction_comparison": comparison.loc[comparison["experiment"] == "E2"],
        "sensor_comparison": comparison.loc[comparison["experiment"] == "E3"],
        "class_metrics": classes,
        "cv_scores": tuning_scores(fitted),
        "sensor_contributions": contributions,
        "confusion_counts": confusion_frame(counts),
        "confusion_normalized": confusion_frame(normalized),
        "top_confusions": top,
        "subject_confusions": subject_errors,
        "reference_subject_metrics": pd.DataFrame(subject_metrics),
    }
    for name, table in output.items():
        table.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "schema_version": 1,
        "smoke": args.smoke,
        "seed": SEED,
        "n_cv_folds": len(folds),
        "reference_model": reference.model,
        "dataset": checks,
        "activity_order": ACTIVITIES,
        "pca_component_counts": pca_thresholds,
        "n_high_correlation_pairs": len(high_correlations),
        "cv_results": comparison.to_dict("records"),
        "class_metrics": classes.to_dict("records"),
        "sensor_contributions": contributions.to_dict("records"),
        "top_confusions": top.to_dict("records"),
        "reference_subject_metrics": subject_metrics,
        "environment": {
            "python": sys.version.split()[0],
            **{key: version(key) for key in ("numpy", "pandas", "scikit-learn", "scipy",
                                             "matplotlib", "joblib", "threadpoolctl")},
        },
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="CSV directory or official UCI ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Check the pipeline with one parameter set per model")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    destination = args.output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        directory = Path(temp)
        with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
            run(args, directory)
        for name in ("tables", "figures"):
            (destination / name).mkdir(parents=True, exist_ok=True)
            for source in (directory / name).iterdir():
                source.replace(destination / name / source.name)
        (directory / "summary.json").replace(destination / "summary.json")
    print(f"Results written to {destination}", flush=True)


if __name__ == "__main__":
    main()
