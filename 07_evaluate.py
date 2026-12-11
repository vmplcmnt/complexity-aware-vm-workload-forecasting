"""Evaluate the frozen systems and time paired predictions on fixed window pools."""
import hashlib
from pathlib import Path

import numpy as np

from experiment import read_json, stage_context, write_json
from forecasting import load_predictor, predict
from routing import ForecastSystem, change_percent, groups, labels, loss_sums, measured, metrics, timing_threads, window_array


def evaluate_split(x, y, systems, folder, batch, identical):
    results = {}
    predictions = {}
    for role, system in systems.items():
        if identical and role == "selected":
            results[role] = dict(results["reference"])
            predictions[role] = predictions["reference"]
            continue
        path = folder / f"{role}.npy"
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=y.shape)
        absolute, squared = 0.0, 0.0
        for start in range(0, len(y), 4096):
            part = slice(start, min(len(y), start + 4096))
            forecast = system(x[part], batch)
            a, s = loss_sums(y[part], forecast)
            absolute += a
            squared += s
            out[part] = forecast
        out.flush()
        predictions[role] = out
        results[role] = metrics(absolute, squared, y.size)
    return results, predictions


def time_pool(ctx, split, x, systems, predictions, folder, identical):
    cfg = ctx.config["timing"]
    batch = cfg["evaluation_batch"]
    count = min(cfg["pool_size"], len(x))
    if min(batch, count, cfg["passes"]) < 1 or cfg["warmups"] < 0:
        raise ValueError("Invalid complete-pipeline timing settings")
    split_index = {"validation": 0, "test": 1}[split]
    rng = np.random.default_rng(np.random.SeedSequence(ctx.seeds["timing"], spawn_key=(split_index,)))
    indices = rng.choice(len(x), size=count, replace=False)
    pool_x = np.ascontiguousarray(x[indices])
    ids = np.asarray(window_array(ctx, split, "ids")[indices], dtype="<i8")
    np.save(folder / "timing_ids.npy", ids)
    digest = hashlib.sha256(ids.tobytes()).hexdigest()
    expected = {role: forecast[indices] for role, forecast in predictions.items()}
    samples = {role: [] for role in systems}
    for i in range(cfg["warmups"] + cfg["passes"]):
        order = ["reference", "selected"] if i % 2 == 0 else ["selected", "reference"]
        for role in (["reference"] if identical else order):
            forecast, us = measured(lambda: systems[role](pool_x, batch), cfg["device"])
            if not np.allclose(forecast, expected[role], rtol=2e-5, atol=1e-3):
                raise ValueError(f"{split} {role} timed predictions differ from evaluated predictions")
            if i >= cfg["warmups"]:
                samples[role].append(us / count)
    if identical:
        samples["selected"] = list(samples["reference"])
    reference = float(np.mean(samples["reference"]))
    selected = float(np.mean(samples["selected"]))
    return {"pool_sha256": digest, "pool_windows": count, "batch": batch, "device": cfg["device"],
            "warmups": cfg["warmups"], "passes": cfg["passes"], "pass_us_per_window": samples,
            "shared_measurement": identical,
            "reference_us_per_window": reference, "selected_us_per_window": selected,
            "change_pct": change_percent(selected, reference)}


def compare_families(ctx, x, y, selection, predictions):
    assignments = labels(ctx, "test")
    k = ctx.config["clustering"]["k"]
    if assignments.shape != (len(y),) or assignments.min() < 0 or assignments.max() >= k:
        raise ValueError("Invalid frozen cluster assignments for the test set")
    timing = ctx.config["timing"]
    device, batch = timing["device"], timing["evaluation_batch"]
    cached_global = {}
    for role, forecasts in predictions.items():
        choice = selection[role]
        if choice["kind"] == "global":
            cached_global[choice["models"][0]["family"]] = forecasts
    rows = []
    for family in ctx.config["predictors"]["families"]:
        cached = cached_global.get(family)
        global_model = load_predictor(ctx.model, "global", family, device) if cached is None else None
        experts = [load_predictor(ctx.model, f"cluster_{j}", family, device) for j in range(k)]
        counts = np.zeros(k, dtype=np.int64)
        # Per cluster and model scope, accumulate absolute and squared errors before pooling.
        sums = np.zeros((k, 2, 2), dtype=np.float64)
        for start in range(0, len(y), 4096):
            part = slice(start, min(start + 4096, len(y)))
            inputs, targets = x[part], y[part]
            global_forecast = predict(global_model, inputs, batch) if cached is None else cached[part]
            for j, indices in enumerate(groups(assignments[part], k)):
                if len(indices):
                    observed = targets[indices]
                    counts[j] += len(indices)
                    sums[j, 0] += loss_sums(observed, global_forecast[indices])
                    sums[j, 1] += loss_sums(observed, predict(experts[j], inputs[indices], batch))
        totals = [("all", counts.sum(), sums.sum(axis=0))]
        totals.extend((f"cluster_{j}", counts[j], sums[j]) for j in range(k))
        for scope, windows, losses in totals:
            row = {"split": "test", "family": family, "scope": scope, "windows": int(windows), "horizon": y.shape[1]}
            for name, (absolute, squared) in zip(("global", "specialist"), losses):
                scores = metrics(absolute, squared, int(windows) * y.shape[1]) if windows else {"mae": None, "rmse": None}
                row.update({name + "_" + metric: score for metric, score in scores.items()})
            for metric in ("mae", "rmse"):
                row[metric + "_change_pct"] = (change_percent(row["specialist_" + metric], row["global_" + metric])
                                                 if windows else None)
            rows.append(row)
    return rows


def evaluate(ctx):
    selection = read_json(ctx.model / "routes" / "selection.json")
    timing = ctx.config["timing"]
    horizon = window_array(ctx, "validation", "Y").shape[1]
    roles = ("reference", "selected")
    identical = selection["selected"]["name"] == selection["reference"]["name"]
    reference = ForecastSystem(ctx.model, selection["reference"], timing["device"], horizon)
    selected = reference if identical else ForecastSystem(ctx.model, selection["selected"], timing["device"], horizon)
    systems = {"reference": reference, "selected": selected}
    results, timings = {}, {}
    for split in ("validation", "test"):
        x, y = (window_array(ctx, split, field) for field in ("X", "Y"))
        if not len(y) or len(y) != len(x) or y.shape[1] != horizon:
            raise ValueError(f"Invalid evaluation windows for {split}")
        folder = ctx.data / "evaluation" / split
        folder.mkdir(parents=True, exist_ok=True)
        scores, predictions = evaluate_split(x, y, systems, folder, timing["evaluation_batch"], identical)
        if split == "validation":
            for role in roles:
                for metric in ("mae", "rmse"):
                    if not np.isclose(scores[role][metric], selection[role]["validation"][metric],
                                      rtol=2e-5, atol=1e-3):
                        raise ValueError(f"Recomputed validation {metric} differs from selection for {role}")
        metric = selection["metric"]
        limit = (1 + selection["tolerance"]) * scores["reference"][metric]
        results[split] = {**scores, "windows": len(y),
                          "prediction_files": {role: Path(predictions[role].filename).name for role in roles},
                          "change_pct": {m: change_percent(scores["selected"][m], scores["reference"][m])
                                         for m in ("mae", "rmse")},
                          "within_tolerance": scores["selected"][metric] <= limit}
        timings[split] = time_pool(ctx, split, x, systems, predictions, folder, identical)
        if split == "test":
            comparison = compare_families(ctx, x, y, selection, predictions)
            write_json(ctx.data / "evaluation" / "model_comparison.json", comparison)
    write_json(ctx.data / "evaluation" / "summary.json", {
        "reference": selection["reference"]["name"], "selected": selection["selected"]["name"],
        "metric": selection["metric"], "tolerance": selection["tolerance"],
        "splits": results, "timing": timings,
    })


if __name__ == "__main__":
    with stage_context(7) as context:
        with timing_threads(context):
            evaluate(context)
