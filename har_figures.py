"""Produce training-set summaries and report-ready figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from har_data import ACTIVITIES, ACTIVITY_NAMES, REPRESENTATIVE_FEATURES


COLORS = ("#205785", "#2F7186", "#378378", "#BB7952", "#9B5470", "#6A568D")
FEATURE_NAMES = (
    "Body acceleration magnitude · mean",
    "Gyroscope magnitude · standard deviation",
    "Gravity acceleration X · mean",
    "Gravity acceleration Y · mean",
    "Gravity acceleration Z · mean",
    "Body acceleration magnitude · spectral energy",
    "Gyroscope X · spectral energy",
)


def save_figure(figure, directory, name):
    figure.savefig(directory / f"{name}.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_distribution(distribution, directory):
    train = distribution[distribution["split"] == "train"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), layout="constrained")
    for ax, key, label in zip(axes, ("n_windows", "n_subjects"), ("Windows", "Subjects")):
        bars = ax.bar(ACTIVITY_NAMES, train[key], color=COLORS, width=0.7)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set_ylim(0, 1.18 * max(train[key]))
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)
    save_figure(figure, directory, "dataset_distribution")


def describe_features(train, directory):
    subject_medians = (
        train.groupby(["subject", "Activity"], sort=True)[list(REPRESENTATIVE_FEATURES)]
        .median()
        .reset_index()
    )
    figure, axes = plt.subplots(2, 4, figsize=(13.5, 6.6), layout="constrained")
    statistics = []
    for ax, feature, title in zip(axes.flat, REPRESENTATIVE_FEATURES, FEATURE_NAMES):
        values = [
            subject_medians.loc[subject_medians["Activity"] == activity, feature].dropna()
            for activity in ACTIVITIES
        ]
        boxes = ax.boxplot(values, tick_labels=ACTIVITY_NAMES, patch_artist=True, widths=0.55)
        for box, color in zip(boxes["boxes"], COLORS):
            box.set_facecolor(color)
            box.set_alpha(0.75)
        for median in boxes["medians"]:
            median.set_color("#111827")
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.grid(axis="y", alpha=0.22)
        for activity, sample in zip(ACTIVITIES, values):
            q1, median, q3 = sample.quantile([0.25, 0.5, 0.75])
            statistics.append(
                {
                    "feature": feature,
                    "activity": activity,
                    "n_subjects": len(sample),
                    "q1": q1,
                    "median": median,
                    "q3": q3,
                    "iqr": q3 - q1,
                }
            )
    axes[1, 3].axis("off")
    figure.supylabel("Normalized feature value")
    save_figure(figure, directory, "feature_distributions")
    return pd.DataFrame(statistics)


def describe_correlations(train, columns, directory):
    matrix = train[columns].corr(method="pearson")
    coefficients = matrix.to_numpy()
    eligible = np.triu(np.abs(coefficients) >= 0.95, k=1)
    rows, cols = np.nonzero(eligible)
    pairs = pd.DataFrame(
        {
            "feature_1": matrix.index[rows],
            "feature_2": matrix.columns[cols],
            "pearson_r": coefficients[rows, cols],
            "abs_pearson_r": np.abs(coefficients[rows, cols]),
        }
    ).sort_values(["abs_pearson_r", "feature_1", "feature_2"], ascending=[False, True, True])

    # Include a standard deviation/energy pair from each available sensor domain.
    heatmap_features = list(REPRESENTATIVE_FEATURES)
    for name in (
        "tBodyAcc-std()-X", "tBodyAcc-energy()-X",
        "tBodyGyro-std()-X", "tBodyGyro-energy()-X",
        "fBodyGyro-std()-X",
    ):
        if name in columns:
            heatmap_features.append(name)
    heatmap = matrix.loc[heatmap_features, heatmap_features]
    figure, ax = plt.subplots(figsize=(9, 7.4), layout="constrained")
    colors = ax.imshow(heatmap, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(heatmap_features)), heatmap_features, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(heatmap_features)), heatmap_features, fontsize=8)
    for y, row in enumerate(heatmap.to_numpy()):
        for x, value in enumerate(row):
            ax.text(
                x, y, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.58 else "#15263A", fontsize=6.5,
            )
    figure.colorbar(colors, ax=ax, shrink=0.76, label="Pearson r")
    save_figure(figure, directory, "correlation_heatmap")
    return pairs


def describe_pca(train, columns, directory):
    features = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(train[columns])
    features = VarianceThreshold().fit_transform(features)
    features = StandardScaler().fit_transform(features)
    pca = PCA(svd_solver="full").fit(features)
    cumulative = pca.explained_variance_ratio_.cumsum()
    thresholds = {f"{int(threshold * 100)}": int(np.searchsorted(cumulative, threshold) + 1)
                  for threshold in (0.9, 0.95)}
    components = np.arange(1, len(cumulative) + 1)
    figure, ax = plt.subplots(figsize=(7.7, 4.2), layout="constrained")
    ax.plot(components, 100 * cumulative, color=COLORS[0], linewidth=2)
    for (percentage, component), color in zip(thresholds.items(), (COLORS[3], COLORS[5])):
        ax.axhline(int(percentage), color=color, linestyle="--", linewidth=1)
        ax.axvline(component, color=color, linestyle=":", linewidth=1)
        ax.annotate(f"{percentage}% · {component} PCs", (component, int(percentage)),
                    xytext=(10, -14), textcoords="offset points", color=color, fontsize=9)
    ax.set(xlabel="Principal components", ylabel="Cumulative explained variance (%)",
           xlim=(1, len(cumulative)), ylim=(0, 103))
    ax.grid(alpha=0.2)
    save_figure(figure, directory, "pca_variance")
    table = pd.DataFrame(
        {
            "n_components": components,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance_ratio": cumulative,
        }
    )
    return table, thresholds


def plot_confusion(counts, normalized, directory):
    figure, ax = plt.subplots(figsize=(7.2, 5.8), layout="constrained")
    colors = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    for row, col in np.ndindex(counts.shape):
        rate = normalized[row, col]
        ax.text(col, row, f"{100 * rate:.1f}%\n({counts[row, col]})",
                color="white" if rate > 0.5 else "#17324A", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(ACTIVITY_NAMES)), ACTIVITY_NAMES, rotation=25, ha="right")
    ax.set_yticks(range(len(ACTIVITY_NAMES)), ACTIVITY_NAMES)
    ax.set(xlabel="Predicted activity", ylabel="True activity")
    figure.colorbar(colors, ax=ax, label="Share within true activity", shrink=0.82)
    save_figure(figure, directory, "confusion_matrix")
