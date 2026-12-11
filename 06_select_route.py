"""Select a route for the current run or use 'analyze' on a completed main run."""
import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

from experiment import ROOT, Context, identifier, load_config, read_json, stage_context, write_json
from routing import batch_expectation, groups, labels, loss_sums, metrics, window_array


def validation_loss(ctx, targets, scope, family, indices=None):
    forecast = np.load(ctx.data / "predictions" / f"{scope}__{family}.npy", mmap_mode="r")
    rows = len(targets) if indices is None else len(indices)
    if forecast.shape != (rows, targets.shape[1]):
        raise ValueError(f"{scope}/{family} validation prediction dimensions do not match the targets")
    absolute, squared = 0.0, 0.0
    for start in range(0, rows, 8192):
        part = slice(start, min(rows, start + 8192))
        observed = targets[part] if indices is None else targets[indices[part]]
        a, s = loss_sums(observed, forecast[part])
        absolute += a
        squared += s
    return absolute, squared


def model_row(ctx, targets, scope, family, profile, indices=None):
    rows = len(targets) if indices is None else len(indices)
    absolute, squared = validation_loss(ctx, targets, scope, family, indices)
    curve = profile["predictor_batch_us"][scope][family]
    cost = batch_expectation(profile["selection_batch"], rows / len(targets),
                             {int(n): t for n, t in curve.items()})
    return {"scope": scope, "family": family, "val_windows": rows,
            "absolute_sum": absolute, "squared_sum": squared,
            "validation": metrics(absolute, squared, rows * targets.shape[1]),
            "cost_contribution_us": cost}


def system(rows, elements, overhead, routed):
    absolute = sum(row["absolute_sum"] for row in rows)
    squared = sum(row["squared_sum"] for row in rows)
    kind = "routed" if routed else "global"
    models = [{"scope": row["scope"], "family": row["family"]} for row in rows]
    names = []
    for model, row in zip(models, rows):
        if row.get("empty_validation_fallback"):
            model["empty_validation_fallback"] = True
            names.append(f"global({model['family']})")
        else:
            names.append(model["family"])
    name = kind + ":" + "/".join(names)
    return {"name": name, "kind": kind, "models": models,
            "validation": metrics(absolute, squared, elements),
            "estimated_us_per_window": overhead + sum(row["cost_contribution_us"] for row in rows)}


def select(ctx, metric=None, tolerance=None):
    settings = ctx.config["routing"]
    metric = (settings["metric"] if metric is None else metric).lower()
    tolerance = float(settings["tolerance"] if tolerance is None else tolerance)
    if metric not in {"mae", "rmse"} or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Routing requires a nonnegative finite tolerance and MAE or RMSE")
    profile = read_json(ctx.data / "timing" / "profile.json")
    targets = window_array(ctx, "validation", "Y")
    assignment = labels(ctx, "validation")
    families = ctx.config["predictors"]["families"]
    k = len(profile["predictor_batch_us"]) - 1
    if not len(targets) or len(assignment) != len(targets) or np.any((assignment < 0) | (assignment >= k)):
        raise ValueError("Invalid validation targets or cluster assignments")
    global_rows = [model_row(ctx, targets, "global", f, profile) for f in families]
    direct = [system([row], targets.size, 0.0, False) for row in global_rows]
    reference = min(direct, key=lambda s: (s["validation"][metric], s["estimated_us_per_window"], s["name"]))
    threshold = (1 + tolerance) * reference["validation"][metric]
    specialists = []
    for j, indices in enumerate(groups(assignment, k)):
        if len(indices):
            rows = [model_row(ctx, targets, f"cluster_{j}", family, profile, indices)
                    for family in families]
        else:
            rows = [{**reference["models"][0], "val_windows": 0, "absolute_sum": 0.0,
                     "squared_sum": 0.0, "cost_contribution_us": 0.0, "validation": None,
                     "empty_validation_fallback": True}]
        specialists.append(rows)

    def preference(candidate):
        return candidate["estimated_us_per_window"], candidate["validation"][metric], candidate["name"]

    feasible = [candidate for candidate in direct if candidate["validation"][metric] <= threshold]
    selected = min(feasible, key=preference)
    admissible = len(feasible)
    for rows in itertools.product(*specialists):
        candidate = system(rows, targets.size, profile["gate_us_per_window"], True)
        if candidate["validation"][metric] <= threshold:
            admissible += 1
            if preference(candidate) < preference(selected):
                selected = candidate
    return {
        "metric": metric, "tolerance": tolerance, "threshold": threshold, "reference": reference,
        "selected": selected, "candidates_examined": len(direct) + math.prod(map(len, specialists)),
        "admissible": admissible, "global_candidates": global_rows, "specialist_candidates": specialists,
    }


def analyze(arguments):
    parser = argparse.ArgumentParser(prog=f"{Path(__file__).name} analyze",
                                     description="Rerun route selection on the main run's saved validation forecasts.")
    parser.add_argument("--experiment", type=identifier, required=True)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, help="Optionally verify the original experiment configuration")
    parser.add_argument("--label", type=identifier, required=True, help="New name for this analysis")
    parser.add_argument("--metric", choices=("mae", "rmse"), help="Default: the original metric")
    parser.add_argument("--tolerance", type=float, help="Allowed relative increase, e.g. 0.03 for 3%%")
    args = parser.parse_args(arguments)
    if args.metric is None and args.tolerance is None:
        parser.error("Provide --metric or --tolerance.")
    if args.tolerance is not None and (not math.isfinite(args.tolerance) or args.tolerance < 0):
        parser.error("--tolerance must be finite and nonnegative.")

    root = args.workspace.resolve()
    experiment = root / "data" / args.experiment
    manifest = read_json(experiment / "experiment.json")
    cfg = manifest["config"]
    if args.config is not None and load_config(args.config.resolve()) != cfg:
        parser.error("--config differs from the configuration used for this experiment.")
    data = experiment / "main"
    if read_json(data / "status.json")["status"] != "complete":
        parser.error("Complete the main run before analyzing its validation forecasts.")
    destination = experiment / "analyses" / args.label
    if destination.exists():
        parser.error(f"An analysis named {args.label!r} already exists. Choose a new label.")
    ctx = Context(root, cfg, data, root / "model" / args.experiment / "main", manifest["seeds"]["main"])
    result = select(ctx, metric=args.metric, tolerance=args.tolerance)
    result["analysis"] = {"experiment": args.experiment, "run": "main", "label": args.label,
                          "split": "validation", "original_routing": cfg["routing"]}
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "selection.json"
    try:
        write_json(output, result)
    except Exception:
        destination.rmdir()
        raise
    print(output)


if __name__ == "__main__":
    if sys.argv[1:2] == ["analyze"]:
        analyze(sys.argv[2:])
    else:
        with stage_context(6) as context:
            write_json(context.model / "routes" / "selection.json", select(context))
