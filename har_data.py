"""Read and validate the official UCI smartphone HAR feature tables."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


SEED = 42
ACTIVITIES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)
ACTIVITY_NAMES = ("Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lie")
REPRESENTATIVE_FEATURES = (
    "tBodyAccMag-mean()",
    "tBodyGyroMag-std()",
    "tGravityAcc-mean()-X",
    "tGravityAcc-mean()-Y",
    "tGravityAcc-mean()-Z",
    "fBodyAccMag-energy()",
    "fBodyGyro-energy()-X",
)
N_FEATURES = 561
EXPECTED_SPLITS = {"train": (7352, 21), "test": (2947, 9)}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_pair(directory):
    paths = {split: directory / f"{split}.csv" for split in EXPECTED_SPLITS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing data files: " + ", ".join(missing))
    frames = {split: pd.read_csv(path) for split, path in paths.items()}
    source = {path.name: sha256(path) for path in paths.values()}
    return frames, {"format": "kaggle_csv", "sha256": source}


def member_for(archive, suffix):
    matches = [
        name
        for name in archive.namelist()
        if name.rstrip("/") == suffix or name.endswith("/" + suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one ZIP member for {suffix}; found {len(matches)}")
    return matches[0]


def read_uci_pair(path):
    with ZipFile(path) as archive:
        with archive.open(member_for(archive, "features.txt")) as source:
            features = pd.read_csv(source, sep=r"\s+", header=None).iloc[:, 1].tolist()
        # Match pandas/Kaggle's suffixes for the repeated bands-energy names.
        counts = {}
        columns = []
        for feature in features:
            count = counts.get(feature, 0)
            columns.append(f"{feature}.{count}" if count else feature)
            counts[feature] = count + 1
        with archive.open(member_for(archive, "activity_labels.txt")) as source:
            labels = pd.read_csv(source, sep=r"\s+", header=None).set_index(0)[1]
        frames = {}
        for split in EXPECTED_SPLITS:
            with archive.open(member_for(archive, f"{split}/X_{split}.txt")) as source:
                frame = pd.read_csv(source, sep=r"\s+", header=None, names=columns)
            with archive.open(member_for(archive, f"{split}/subject_{split}.txt")) as source:
                frame["subject"] = pd.read_csv(source, sep=r"\s+", header=None)[0]
            with archive.open(member_for(archive, f"{split}/y_{split}.txt")) as source:
                codes = pd.read_csv(source, sep=r"\s+", header=None)[0]
                frame["Activity"] = codes.map(labels)
            frames[split] = frame
    return frames, {"format": "uci_zip", "sha256": {path.name: sha256(path)}}


def feature_groups(columns):
    groups = []
    for column in columns:
        lowered = column.lower()
        if lowered.startswith("angle("):
            group, domain = "angle", "angle"
        elif "gyro" in lowered:
            group, domain = "gyroscope", lowered[0]
        elif "acc" in lowered or "gravity" in lowered:
            group, domain = "accelerometer", lowered[0]
        else:
            raise ValueError(f"No sensor group for feature {column}")
        groups.append(
            {
                "feature": column,
                "sensor_group": group,
                "domain": {"t": "time", "f": "frequency", "angle": "angle"}[domain],
            }
        )
    return pd.DataFrame(groups)


def load_and_validate(path):
    if path.is_dir():
        frames, source = read_csv_pair(path)
    elif path.is_file() and path.suffix.lower() == ".zip":
        frames, source = read_uci_pair(path)
    else:
        raise FileNotFoundError(f"Expected a data directory or official UCI ZIP: {path}")

    train_columns = frames["train"].columns
    if not train_columns.equals(frames["test"].columns):
        raise ValueError("Training and test columns or column order differ")
    if not {"subject", "Activity"}.issubset(train_columns):
        raise ValueError("Data must include subject and Activity columns")
    columns = train_columns.drop(["subject", "Activity"]).tolist()
    if len(columns) != N_FEATURES or len(set(columns)) != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} distinct feature columns")
    absent_features = set(REPRESENTATIVE_FEATURES).difference(columns)
    if absent_features:
        raise ValueError(f"Representative features missing: {sorted(absent_features)}")
    group_table = feature_groups(columns)

    distribution = []
    checks = {}
    subjects = {}
    for split, frame in frames.items():
        frame["subject"] = pd.to_numeric(frame["subject"], errors="raise")
        ids = frame["subject"].to_numpy(dtype=float)
        if not np.isin(ids, np.arange(1, 31)).all():
            raise ValueError(f"{split} has invalid subject IDs")
        frame["subject"] = frame["subject"].astype(int)
        if frame["Activity"].isna().any() or set(frame["Activity"]) != set(ACTIVITIES):
            raise ValueError(f"{split} has missing or unexpected activity labels")
        subjects[split] = set(frame["subject"])
        n_rows, n_subjects = len(frame), len(subjects[split])
        if (n_rows, n_subjects) != EXPECTED_SPLITS[split]:
            raise ValueError(f"Unexpected {split} size: {n_rows} windows, {n_subjects} subjects")
        features = frame[columns].to_numpy(dtype=float)
        n_non_finite = int(np.isinf(features).sum())
        if n_non_finite:
            raise ValueError(f"{split} contains {n_non_finite} infinite feature values")
        checks[split] = {
            "n_windows": n_rows,
            "n_subjects": n_subjects,
            "subject_ids": sorted(subjects[split]),
            "n_missing_values": int(np.isnan(features).sum()),
            "n_columns_with_missing": int(np.isnan(features).any(axis=0).sum()),
            "n_infinite_values": n_non_finite,
        }
        for activity in ACTIVITIES:
            rows = frame.loc[frame["Activity"] == activity, "subject"]
            distribution.append(
                {
                    "split": split,
                    "activity": activity,
                    "n_windows": int(len(rows)),
                    "n_subjects": int(rows.nunique()),
                }
            )
    overlap = subjects["train"].intersection(subjects["test"])
    if overlap:
        raise ValueError(f"Subjects shared between training and test: {sorted(overlap)}")
    checks.update(
        {
            "n_features": len(columns),
            "subject_overlap": sorted(overlap),
            "sensor_group_counts": group_table["sensor_group"].value_counts().to_dict(),
            "domain_counts": group_table["domain"].value_counts().to_dict(),
            "source": source,
        }
    )
    return frames, columns, group_table, pd.DataFrame(distribution), checks


def group_folds(train, columns):
    labels, subjects = train["Activity"], train["subject"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(train[columns], labels, groups=subjects))
    rows = []
    validation_subjects = set()
    for fold, (fit, validation) in enumerate(folds, start=1):
        fit_subjects = set(subjects.iloc[fit])
        val_subjects = set(subjects.iloc[validation])
        if fit_subjects.intersection(val_subjects) or validation_subjects.intersection(val_subjects):
            raise ValueError(f"Subject leakage in cross-validation fold {fold}")
        validation_subjects.update(val_subjects)
        for role, positions in (("train", fit), ("validation", validation)):
            subset = train.iloc[positions]
            counts = subset["Activity"].value_counts()
            if set(counts.index) != set(ACTIVITIES):
                raise ValueError(f"Fold {fold} {role} does not cover the six activities")
            row = {
                "fold": fold,
                "role": role,
                "n_windows": len(positions),
                "n_subjects": int(subset["subject"].nunique()),
                "subject_ids": " ".join(map(str, sorted(subset["subject"].unique()))),
            }
            row.update({activity: int(counts[activity]) for activity in ACTIVITIES})
            rows.append(row)
    if set(subjects) != validation_subjects:
        raise ValueError("Validation folds do not cover all training subjects")
    return folds, pd.DataFrame(rows)
