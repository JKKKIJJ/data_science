"""Run a PyTorch MLP on the official HAR split with grouped model selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from har_data import ACTIVITIES, SEED, group_folds, load_and_validate
from har_figures import plot_confusion
from run_experiments import confusion_frame, confusion_tables


MODEL = "pytorch_mlp"
FULL = "accelerometer_gyroscope_angle"
CLASS_IDS = np.arange(len(ACTIVITIES))
FEATURE_GROUPS = {
    FULL: ("accelerometer", "gyroscope", "angle"),
    "accelerometer": ("accelerometer",),
    "gyroscope": ("gyroscope",),
    "accelerometer_gyroscope": ("accelerometer", "gyroscope"),
}


def configure_worker(device):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if device != "cpu":
        torch.cuda.set_device(device)


def fit_predict(train_x, train_y, predict_x, params, device, seed):
    import torch
    from torch import nn

    start = perf_counter()
    preprocess = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        VarianceThreshold(),
        StandardScaler(),
    )
    with threadpool_limits(limits=1):
        fit_values = preprocess.fit_transform(train_x).astype(np.float32)
        predict_values = preprocess.transform(predict_x).astype(np.float32)

    torch.manual_seed(seed)
    cuda = device != "cpu"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    x_fit = torch.from_numpy(fit_values).to(device)
    y_fit = torch.from_numpy(train_y).to(device)
    x_predict = torch.from_numpy(predict_values).to(device)
    width = params["hidden_width"]
    model = nn.Sequential(
        nn.Linear(x_fit.shape[1], width),
        nn.ReLU(),
        nn.Dropout(params["dropout"]),
        nn.Linear(width, width // 2),
        nn.ReLU(),
        nn.Dropout(params["dropout"]),
        nn.Linear(width // 2, len(ACTIVITIES)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(params["epochs"]):
        order = torch.randperm(len(x_fit), device=device)
        for indices in order.split(params["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_fit[indices]), y_fit[indices])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        predicted = model(x_predict).argmax(dim=1).cpu().numpy()
    return predicted, {
        "n_features": int(x_fit.shape[1]),
        "device": device,
        "pid": os.getpid(),
        "seconds": perf_counter() - start,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if cuda else 0,
        "optimizer_steps": params["epochs"] * len(order.split(params["batch_size"])),
        "seed": seed,
    }


def score_candidate(condition, candidate, train_x, train_y, folds, params, device):
    records = []
    for fold, (fit_rows, val_rows) in enumerate(folds, 1):
        prediction, fit = fit_predict(
            train_x[fit_rows], train_y[fit_rows], train_x[val_rows], params, device, SEED + fold,
        )
        score = f1_score(train_y[val_rows], prediction, labels=CLASS_IDS, average="macro", zero_division=0)
        row = {"experiment": "E4", "condition": condition, "candidate": candidate, "fold": fold,
               "macro_f1": score, **params, **fit}
        records.append(row)
        print(f"E4 {device} {condition} candidate {candidate} fold {fold}: Macro-F1 {score:.6f}", flush=True)
    return records


def model_parameters(smoke):
    return [
        {
            "hidden_width": width,
            "epochs": 2 if smoke else 35,
            "dropout": 0.2,
            "batch_size": 256,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
        }
        for width in ((128,) if smoke else (128, 256))
    ]


def evaluate(test, fitted, audit, final_fits):
    true = test["Activity"].to_numpy()
    comparison = []
    class_records = []
    predictions = []
    for condition, (candidate, mean, std, params) in fitted.items():
        prediction_ids, train = final_fits[condition]
        predicted = np.asarray(ACTIVITIES)[prediction_ids]
        precision, recall, f1, support = precision_recall_fscore_support(
            true, predicted, labels=ACTIVITIES, zero_division=0,
        )
        cv_devices = audit.loc[audit["condition"].eq(condition) & audit["candidate"].eq(candidate), "device"]
        comparison.append({
            "experiment": "E4",
            "condition": condition,
            "model": MODEL,
            "n_input_features": int(train["n_input_features"]),
            "n_features": train["n_features"],
            "candidate": candidate,
            "cv_macro_f1_mean": mean,
            "cv_macro_f1_std": std,
            "accuracy": float(accuracy_score(true, predicted)),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "best_params": json.dumps(params, sort_keys=True),
            "cv_devices": " ".join(sorted(cv_devices.unique())),
            "refit_device": train["device"],
            "refit_seconds": train["seconds"],
        })
        for activity, p, r, f, n in zip(ACTIVITIES, precision, recall, f1, support):
            class_records.append({"experiment": "E4", "condition": condition, "model": MODEL,
                                  "activity": activity, "precision": p, "recall": r, "f1": f,
                                  "support": int(n)})
        prediction_table = test[["subject", "Activity"]].rename(columns={"Activity": "true_activity"}).copy()
        prediction_table["predicted_activity"] = predicted
        prediction_table["condition"] = condition
        predictions.append(prediction_table)
    return pd.DataFrame(comparison), pd.DataFrame(class_records), pd.concat(predictions, ignore_index=True)


def run(args, directory, devices, torch):
    started = datetime.now(timezone.utc)
    tables = directory / "tables"
    figures = directory / "figures"
    tables.mkdir()
    figures.mkdir()
    frames, columns, groups, _, checks = load_and_validate(args.data_dir)
    train, test = frames["train"], frames["test"]
    folds, cv_splits = group_folds(train, columns)
    train_y = train["Activity"].map({activity: index for index, activity in enumerate(ACTIVITIES)}).to_numpy()
    x_columns = {key: groups.loc[groups["sensor_group"].isin(included), "feature"].tolist()
                 for key, included in FEATURE_GROUPS.items()}
    train_views = {key: train[features].to_numpy(dtype=np.float32) for key, features in x_columns.items()}
    parameters = model_parameters(args.smoke)
    print(f"E4 using {', '.join(devices)} for {len(folds)} grouped folds plus final refits", flush=True)

    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn"), initializer=configure_worker, initargs=(device,),
        )) for device in devices]
        tasks = []
        for condition_index, (condition, train_x) in enumerate(train_views.items()):
            for candidate_index, params in enumerate(parameters):
                slot = (condition_index + candidate_index) % len(workers)
                tasks.append(workers[slot].submit(
                    score_candidate, condition, candidate_index + 1, train_x, train_y, folds, params, devices[slot],
                ))
        audit = pd.DataFrame([row for task in as_completed(tasks) for row in task.result()])
        audit = audit.sort_values(["condition", "candidate", "fold"], ignore_index=True)
        if set(audit["device"]) != set(devices):
            raise RuntimeError("A requested device did not train a grouped CV candidate")
        if any(device.startswith("cuda:") for device in devices) and (audit["peak_memory_bytes"] <= 0).any():
            raise RuntimeError("CUDA training did not report allocated device memory")

        fitted = {}
        final_tasks = {}
        for index, (condition, train_x) in enumerate(train_views.items()):
            scores = audit.loc[audit["condition"].eq(condition)].groupby("candidate")["macro_f1"]
            means = scores.mean()
            candidate = int(means.idxmax())
            params = parameters[candidate - 1]
            fitted[condition] = (candidate, float(means.loc[candidate]), float(scores.std(ddof=0).loc[candidate]), params)
            slot = index % len(workers)
            testing = test[x_columns[condition]].to_numpy(dtype=np.float32)
            final_tasks[condition] = workers[slot].submit(fit_predict, train_x, train_y, testing, params, devices[slot], SEED)
        final_fits = {condition: task.result() for condition, task in final_tasks.items()}

    refits = []
    for condition, (_, fit) in final_fits.items():
        fit["n_input_features"] = len(x_columns[condition])
        refits.append({"experiment": "E4", "condition": condition, **fit})
        print(f"E4 {fit['device']} {condition} final refit complete in {fit['seconds']:.2f}s", flush=True)
    comparison, classes, predictions = evaluate(test, fitted, audit, final_fits)
    counts, normalized, top, subject_errors = confusion_tables(predictions.loc[predictions["condition"].eq(FULL)])
    plot_confusion(counts, normalized, figures)
    output = {
        "cv_splits": cv_splits,
        "cv_scores": audit,
        "final_refits": pd.DataFrame(refits),
        "model_comparison": comparison,
        "class_metrics": classes,
        "test_predictions": predictions,
        "confusion_counts": confusion_frame(counts),
        "confusion_normalized": confusion_frame(normalized),
        "top_confusions": top,
        "subject_confusions": subject_errors,
    }
    for name, table in output.items():
        table.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig")
    hardware = []
    for device in devices:
        evidence = audit.loc[audit["device"].eq(device)]
        info = {"device": device, "cv_fits": len(evidence), "worker_pids": sorted(map(int, evidence["pid"].unique())),
                "cv_optimizer_steps": int(evidence["optimizer_steps"].sum()),
                "cv_peak_memory_bytes": int(evidence["peak_memory_bytes"].max())}
        if device != "cpu":
            properties = torch.cuda.get_device_properties(device)
            info.update({"name": properties.name, "capability": list(torch.cuda.get_device_capability(device)),
                         "total_memory_bytes": properties.total_memory})
        hardware.append(info)
    summary = {
        "schema_version": 1,
        "experiment": "E4",
        "smoke": args.smoke,
        "seed": SEED,
        "n_cv_folds": len(folds),
        "dataset": checks,
        "activity_order": ACTIVITIES,
        "reference_condition": FULL,
        "parameters": parameters,
        "model_comparison": comparison.to_dict("records"),
        "class_metrics": classes.to_dict("records"),
        "top_confusions": top.to_dict("records"),
        "final_refits": refits,
        "environment": {"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"), "devices": hardware},
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="CSV directory or official UCI ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path("gpu_results"))
    parser.add_argument("--devices", nargs="+", default=("0", "1"), help="CUDA indices visible to PyTorch")
    parser.add_argument("--smoke", action="store_true", help="Run one small configuration per condition")
    args = parser.parse_args()
    if args.devices == ["cpu"] and args.smoke:
        devices = ["cpu"]
    else:
        try:
            indices = [int(index) for index in args.devices]
        except ValueError:
            parser.error("Use integer CUDA indices or --smoke --devices cpu")
        if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
            parser.error("CUDA indices must be non-negative and unique")
        if len(indices) > len(FEATURE_GROUPS):
            parser.error(f"Use at most {len(FEATURE_GROUPS)} devices")
        devices = [f"cuda:{index}" for index in indices]

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        import torch
    except ImportError:
        parser.error("Install PyTorch using the platform-appropriate wheel before running E4")
    if devices != ["cpu"] and any(index >= torch.cuda.device_count() for index in indices):
        parser.error(f"Requested {', '.join(devices)} with {torch.cuda.device_count()} visible CUDA devices")

    destination = args.output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        directory = Path(temp)
        run(args, directory, devices, torch)
        for name in ("tables", "figures"):
            (destination / name).mkdir(parents=True, exist_ok=True)
            for source in (directory / name).iterdir():
                source.replace(destination / name / source.name)
        (directory / "summary.json").replace(destination / "summary.json")


if __name__ == "__main__":
    main()
