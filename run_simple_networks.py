"""Compare two lightweight PyTorch classifiers on the official HAR split."""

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
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from har_data import ACTIVITIES, SEED, group_folds, load_and_validate
from har_figures import plot_confusion
from run_experiments import confusion_frame, confusion_tables
from run_gpu_experiments import CLASS_IDS, configure_worker, evaluate, model_parameters


MODELS = ("single_hidden_mlp", "sensor_branch_mlp")
SENSORS = ("accelerometer", "gyroscope", "angle")


def build_network(model_name, dimensions, width, dropout):
    import torch
    from torch import nn

    def encoder(n_inputs, n_outputs):
        return nn.Sequential(nn.Linear(n_inputs, n_outputs), nn.ReLU(), nn.Dropout(dropout))

    if model_name == "single_hidden_mlp":
        return nn.Sequential(encoder(sum(dimensions), width), nn.Linear(width, len(ACTIVITIES)))

    class SensorBranches(nn.Module):
        def __init__(self):
            super().__init__()
            self.accelerometer = encoder(dimensions[0], width // 2)
            self.gyroscope = encoder(dimensions[1], width // 2)
            self.output = nn.Linear(width + dimensions[2], len(ACTIVITIES))

        def forward(self, values):
            acceleration, gyroscope, angle = values.split(dimensions, dim=1)
            combined = torch.cat((self.accelerometer(acceleration), self.gyroscope(gyroscope), angle), dim=1)
            return self.output(combined)

    return SensorBranches()


def fit_predict(model_name, train_x, train_y, prediction_x, sensor_sizes, params, device, seed):
    import torch
    from torch import nn

    start = perf_counter()
    preprocess = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), VarianceThreshold(), StandardScaler(),
    )
    with threadpool_limits(limits=1):
        fit_values = preprocess.fit_transform(train_x).astype(np.float32)
        prediction_values = preprocess.transform(prediction_x).astype(np.float32)
    retained = preprocess.named_steps["variancethreshold"].get_support()
    dimensions = tuple(int(chunk.sum()) for chunk in np.split(retained, np.cumsum(sensor_sizes)[:-1]))

    torch.manual_seed(seed)
    cuda = device != "cpu"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    x_fit = torch.from_numpy(fit_values).to(device)
    y_fit = torch.from_numpy(train_y).to(device)
    x_predict = torch.from_numpy(prediction_values).to(device)
    model = build_network(model_name, dimensions, params["hidden_width"], params["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    loss_function = nn.CrossEntropyLoss()
    model.train()
    for _ in range(params["epochs"]):
        order = torch.randperm(len(x_fit), device=device)
        for indices in order.split(params["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x_fit[indices]), y_fit[indices])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        prediction = model(x_predict).argmax(dim=1).cpu().numpy()
    steps_per_epoch = (len(x_fit) + params["batch_size"] - 1) // params["batch_size"]
    return prediction, {
        "n_input_features": int(train_x.shape[1]),
        "n_features": int(x_fit.shape[1]),
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": device,
        "pid": os.getpid(),
        "seconds": perf_counter() - start,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if cuda else 0,
        "optimizer_steps": steps_per_epoch * params["epochs"],
        "seed": seed,
    }


def score_candidate(model, candidate, train_x, train_y, folds, sensor_sizes, params, device):
    records = []
    for fold, (fit_rows, val_rows) in enumerate(folds, 1):
        prediction, fit = fit_predict(
            model, train_x[fit_rows], train_y[fit_rows], train_x[val_rows], sensor_sizes, params, device, SEED + fold,
        )
        score = f1_score(train_y[val_rows], prediction, labels=CLASS_IDS, average="macro", zero_division=0)
        records.append({"experiment": "E5", "condition": model, "model": model, "candidate": candidate,
                        "fold": fold, "macro_f1": score, **params, **fit})
        print(f"E5 {device} {model} candidate {candidate} fold {fold}: Macro-F1 {score:.6f}", flush=True)
    return records


def train_models(train_x, train_y, test, features, folds, sensor_sizes, params, devices):
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn"), initializer=configure_worker, initargs=(device,),
        )) for device in devices]
        tasks = []
        for model_index, model in enumerate(MODELS):
            for candidate_index, candidate in enumerate(params):
                slot = (model_index + candidate_index) % len(workers)
                tasks.append(workers[slot].submit(
                    score_candidate, model, candidate_index + 1, train_x, train_y, folds, sensor_sizes,
                    candidate, devices[slot],
                ))
        audit = pd.DataFrame([row for task in as_completed(tasks) for row in task.result()])
        audit = audit.sort_values(["model", "candidate", "fold"], ignore_index=True)
        if set(audit["device"]) != set(devices) or len(audit) != len(MODELS) * len(params) * len(folds):
            raise RuntimeError("Grouped CV did not finish on the requested devices")
        if devices != ["cpu"] and (audit["peak_memory_bytes"] <= 0).any():
            raise RuntimeError("At least one CUDA training job has no GPU allocation")

        fitted = {}
        for model in MODELS:
            scores = audit.loc[audit["model"].eq(model)].groupby("candidate")["macro_f1"]
            means = scores.mean()
            candidate = int(means.idxmax())
            fitted[model] = (candidate, float(means.loc[candidate]), float(scores.std(ddof=0).loc[candidate]),
                             params[candidate - 1])

        test_x = test[features].to_numpy(dtype=np.float32)
        final = {}
        for model_index, model in enumerate(MODELS):
            slot = model_index % len(workers)
            final[model] = workers[slot].submit(
                fit_predict, model, train_x, train_y, test_x, sensor_sizes, fitted[model][3], devices[slot], SEED,
            )
        final_fits = {model: task.result() for model, task in final.items()}
    return fitted, audit, final_fits


def device_audit(torch, devices, audit, refits):
    rows = []
    for device in devices:
        cv = audit.loc[audit["device"].eq(device)]
        final = refits.loc[refits["device"].eq(device)]
        row = {
            "device": device,
            "worker_pids": sorted(map(int, cv["pid"].unique())),
            "cv_fits": len(cv),
            "cv_optimizer_steps": int(cv["optimizer_steps"].sum()),
            "cv_peak_memory_bytes": int(cv["peak_memory_bytes"].max()),
            "final_refits": len(final),
            "final_optimizer_steps": int(final["optimizer_steps"].sum()),
        }
        if device != "cpu":
            properties = torch.cuda.get_device_properties(device)
            row.update(name=properties.name, capability=list(torch.cuda.get_device_capability(device)),
                       total_memory_bytes=properties.total_memory)
        rows.append(row)
    return rows


def run(args, output, devices, torch):
    started = datetime.now(timezone.utc)
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir()
    figures.mkdir()
    frames, columns, sensor_groups, _, checks = load_and_validate(args.data_dir)
    train, test = frames["train"], frames["test"]
    folds, cv_splits = group_folds(train, columns)
    features_by_group = [sensor_groups.loc[sensor_groups["sensor_group"].eq(sensor), "feature"].tolist()
                         for sensor in SENSORS]
    features = [feature for group in features_by_group for feature in group]
    sensor_sizes = tuple(map(len, features_by_group))
    train_x = train[features].to_numpy(dtype=np.float32)
    train_y = train["Activity"].map({activity: index for index, activity in enumerate(ACTIVITIES)}).to_numpy()
    template = model_parameters(args.smoke)[0]
    params = [{**template, "hidden_width": width} for width in ((64,) if args.smoke else (64, 128))]
    print(f"E5 using {', '.join(devices)} with {len(folds)} grouped folds and {sensor_sizes} input groups", flush=True)
    fitted, audit, final_fits = train_models(
        train_x, train_y, test, features, folds, sensor_sizes, params, devices,
    )

    # In E5, each evaluation condition corresponds to a network architecture.
    comparison, classes, predictions = evaluate(test, fitted, audit, final_fits)
    comparison = comparison.assign(experiment="E5", model=comparison["condition"])
    comparison["n_parameters"] = comparison["model"].map({model: fit["n_parameters"]
                                                         for model, (_, fit) in final_fits.items()})
    classes = classes.assign(experiment="E5", model=classes["condition"])
    predictions = predictions.assign(model=predictions["condition"])
    refits = pd.DataFrame([{"experiment": "E5", "condition": model, "model": model, **fit}
                           for model, (_, fit) in final_fits.items()])
    reference = max(fitted, key=lambda model: fitted[model][1])
    counts, normalized, top, subject_errors = confusion_tables(predictions.loc[predictions["model"].eq(reference)])
    plot_confusion(counts, normalized, figures)
    for name, table in {
        "cv_splits": cv_splits, "cv_scores": audit, "final_refits": refits,
        "model_comparison": comparison, "class_metrics": classes, "test_predictions": predictions,
        "confusion_counts": confusion_frame(counts), "confusion_normalized": confusion_frame(normalized),
        "top_confusions": top, "subject_confusions": subject_errors,
    }.items():
        table.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig")
    for row in refits.to_dict("records"):
        print(f"E5 {row['device']} {row['model']} final refit complete in {row['seconds']:.2f}s", flush=True)
    summary = {
        "schema_version": 1,
        "experiment": "E5",
        "smoke": args.smoke,
        "seed": SEED,
        "n_cv_folds": len(folds),
        "dataset": checks,
        "activity_order": ACTIVITIES,
        "reference_model": reference,
        "parameters": params,
        "model_comparison": comparison.to_dict("records"),
        "class_metrics": classes.to_dict("records"),
        "top_confusions": top.to_dict("records"),
        "final_refits": refits.to_dict("records"),
        "environment": {"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                        "devices": device_audit(torch, devices, audit, refits)},
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="CSV directory or official UCI ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path("simple_results"))
    parser.add_argument("--devices", nargs="+", default=("0",), help="CUDA indices visible to PyTorch")
    parser.add_argument("--smoke", action="store_true", help="Run one configuration for two epochs per model")
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        import torch
    except ImportError:
        parser.error("Install a platform-appropriate PyTorch wheel to run E5")
    if args.smoke and args.devices == ["cpu"]:
        devices = ["cpu"]
    else:
        try:
            indices = [int(value) for value in args.devices]
        except ValueError:
            parser.error("Use integer CUDA indices or --smoke --devices cpu")
        n_cuda = torch.cuda.device_count()
        if len(indices) > len(MODELS) or len(set(indices)) != len(indices):
            parser.error("Provide one or two unique CUDA indices")
        if any(index < 0 or index >= n_cuda for index in indices):
            parser.error(f"Requested CUDA indices {indices} with {n_cuda} visible CUDA devices")
        devices = [f"cuda:{index}" for index in indices]

    destination = args.output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        output = Path(temp)
        run(args, output, devices, torch)
        for name in ("tables", "figures"):
            (destination / name).mkdir(parents=True, exist_ok=True)
            for source in (output / name).iterdir():
                source.replace(destination / name / source.name)
        (output / "summary.json").replace(destination / "summary.json")


if __name__ == "__main__":
    main()
