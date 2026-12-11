"""Render one experiment's main run and stability study from saved results."""
import csv
import json
import statistics
from collections import Counter
from html import escape

from experiment import arguments, load_config, read_json, seed_schedule, verified_manifest


def value(item):
    if item is None:
        return "—"
    if isinstance(item, bool):
        return "yes" if item else "no"
    if isinstance(item, float):
        return f"{item:.6g}"
    if isinstance(item, (list, dict)):
        return json.dumps(item, ensure_ascii=False)
    return str(item)


def table(headers, rows):
    head = "".join(f"<th>{escape(title)}</th>" for title in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(value(item))}</td>" for item in row) + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def details(title, record):
    return (f"<details><summary>{escape(title)}</summary><pre>" +
            escape(json.dumps(record, indent=2, ensure_ascii=False)) + "</pre></details>")


def read_run(data, name, seeds):
    folder = data / name
    status_path = folder / "status.json"
    status = read_json(status_path) if status_path.is_file() else {"status": "not started"}
    row = {"run": name, "status": status["status"], "clustering_seed": seeds["clustering"],
           "training_seed": seeds["training"], "error": status.get("error", "")}
    if row["status"] != "complete":
        return row
    result = read_json(folder / "evaluation" / "summary.json")
    row.update(reference=result["reference"], selected=result["selected"])
    for split, scores in result["splits"].items():
        timing = result["timing"][split]
        row[f"{split}_windows"] = scores["windows"]
        row[f"{split}_within_tolerance"] = scores["within_tolerance"]
        for role in ("reference", "selected"):
            for metric in ("mae", "rmse"):
                row[f"{split}_{role}_{metric}"] = scores[role][metric]
            row[f"{split}_{role}_us_per_window"] = timing[role + "_us_per_window"]
        for metric in ("mae", "rmse"):
            row[f"{split}_{metric}_change_pct"] = scores["change_pct"][metric]
        row[f"{split}_time_change_pct"] = timing["change_pct"]
        row[f"{split}_timing_pool_sha256"] = timing["pool_sha256"]
    return row


def comparison_section(rows):
    fields = ("family", "windows", "global_mae", "specialist_mae", "mae_change_pct",
              "global_rmse", "specialist_rmse", "rmse_change_pct")
    headers = ("Predictor family", "Test windows", "Global MAE", "Specialist MAE", "Δ MAE (%)",
               "Global RMSE", "Specialist RMSE", "Δ RMSE (%)")
    return ("<h3>Test accuracy by predictor family</h3>"
            "<p>Each row compares a global predictor with the experts trained for its workload clusters. "
            "Errors use the same test windows and forecast horizons. MAE and RMSE are in CPU percentage points. "
            "A negative change means the specialists reduced error.</p>" +
            table(headers, [[r[key] for key in fields] for r in rows if r["scope"] == "all"]) +
            "<details><summary>Test accuracy within each cluster</summary>" +
            table(("Cluster", *headers), [[r["scope"], *(r[key] for key in fields)] for r in rows if r["scope"] != "all"]) +
            "</details>")


def main_section(data, model, comparisons):
    folder = data / "main"
    scores = read_json(folder / "evaluation" / "summary.json")
    selection = read_json(model / "main" / "routes" / "selection.json")
    windows = read_json(folder / "windows" / "summary.json")
    clusters = read_json(folder / "features" / "summary.json")
    fits = read_json(folder / "predictions" / "summary.json")["candidates"]
    sections = ["<h2>Main run</h2>", table(
        ["Global reference", "Selected system", "Validation metric", "Allowed increase"],
        [[scores["reference"], scores["selected"], scores["metric"].upper(), f"{100 * scores['tolerance']:g}%"]])]
    sections += ["<h3>Forecast accuracy</h3>", table(
        ["Split", "Windows", "Reference MAE", "Selected MAE", "Δ MAE (%)", "Reference RMSE",
         "Selected RMSE", "Δ RMSE (%)", "Within tolerance"],
        [[s, v["windows"], v["reference"]["mae"], v["selected"]["mae"], v["change_pct"]["mae"],
          v["reference"]["rmse"], v["selected"]["rmse"], v["change_pct"]["rmse"], v["within_tolerance"]]
         for s, v in scores["splits"].items()])]
    if comparisons:
        sections.append(comparison_section(comparisons))
    sections += ["<h3>Inference cost</h3>", table(
        ["System", "Validation selection estimate (µs/window)", "Measured validation (µs/window)",
         "Measured test (µs/window)"],
        [[selection[role]["name"], selection[role]["estimated_us_per_window"],
          scores["timing"]["validation"][role + "_us_per_window"],
          scores["timing"]["test"][role + "_us_per_window"]] for role in ("reference", "selected")]),
                 "<h3>Complete-pipeline timing</h3>", table(
        ["Split", "Device", "Batch", "Pool", "Warm-ups", "Passes", "Reference (µs/window)",
         "Selected (µs/window)", "Δ time (%)"],
        [[s, v["device"], v["batch"], v["pool_windows"], v["warmups"], v["passes"],
          v["reference_us_per_window"], v["selected_us_per_window"], v["change_pct"]]
         for s, v in scores["timing"].items()])]
    sections += ["<h3>Data and fitted predictors</h3>",
                 table(["Cohort filter", "VMs"], windows["filters"].items()),
                 table(["Split", "Time interval (s)", "VMs", "Forecast windows", "Windows per cluster"],
                       [[s, windows["split_bounds"][s], windows["vm_counts"][s],
                         windows["window_counts"][s], counts] for s, counts in clusters["cluster_counts"].items()]),
                 details("VM cohort, time boundaries and window identities", windows),
                 details("Raw input inventory", read_json(folder / "traces" / "summary.json")),
                 details("Training feature transformation and cluster sizes", clusters),
                 table(["Scope", "Predictor", "Training windows", "Validation windows",
                        "Validation MAE", "Validation RMSE", "Best epoch"],
                       [[fit.get(k) for k in ("scope", "family", "train_windows", "validation_windows",
                                              "validation_mae", "validation_rmse", "best_epoch")] for fit in fits]),
                 details("Predictor settings and fitting results", fits),
                 details("Validation selection and estimated costs", selection),
                 details("Per-predictor timing profiles", read_json(folder / "timing" / "profile.json")),
                 details("Timed passes and pool identities", scores["timing"]),
                 details("Elapsed seconds by stage", read_json(folder / "status.json")["stages_seconds"])]
    return "".join(sections)


def stability_section(rows):
    completed = [row for row in rows if row["status"] == "complete"]
    sections = ["<h2>Stability</h2>",
                f"<p>{len(completed)} of {len(rows)} additional full runs completed. "
                "The VM cohort, forecast windows and timing pools are fixed. Each repeat "
                "refits the models and selects its route on validation.</p>"]
    metrics = ["mae_change_pct", "rmse_change_pct", "time_change_pct"]
    stats = []
    for split in ("validation", "test"):
        for key in metrics:
            values = [r[f"{split}_{key}"] for r in completed if r[f"{split}_{key}"] is not None]
            if values:
                stats.append([split, key.split("_")[0].upper(), len(values), statistics.mean(values),
                              statistics.stdev(values) if len(values) > 1 else None, min(values), max(values)])
    if completed:
        absolute_stats = []
        for split in ("validation", "test"):
            for role in ("reference", "selected"):
                for key, unit in (("mae", "MAE (pp)"), ("rmse", "RMSE (pp)"), ("us_per_window", "µs/window")):
                    values = [r[f"{split}_{role}_{key}"] for r in completed]
                    absolute_stats.append([split, role, unit, statistics.mean(values),
                                           statistics.stdev(values) if len(values) > 1 else None,
                                           min(values), max(values)])
        sections += ["<p>Changes are paired within each run. Negative values indicate lower error or time.</p>",
                     table(["Split", "Measure", "Pairs", "Mean Δ (%)", "Sample SD (pp)", "Min Δ (%)",
                            "Max Δ (%)"], stats),
                     table(["Split", "System", "Absolute measure", "Mean", "Sample SD", "Min", "Max"],
                           absolute_stats),
                     table(["Split", "Within tolerance", "Completed"],
                           [[s, sum(bool(r[f"{s}_within_tolerance"]) for r in completed), len(completed)]
                            for s in ("validation", "test")]),
                     table(["Selected system", "Runs"], Counter(r["selected"] for r in completed).most_common())]
    keys = ("run", "status", "clustering_seed", "training_seed", "reference", "selected",
            "test_mae_change_pct", "test_rmse_change_pct", "test_time_change_pct", "error")
    sections.append(table(["Run", "Status", "Clustering seed", "Training seed", "Reference", "Selected",
                           "Test Δ MAE (%)", "Test Δ RMSE (%)", "Test Δ time (%)", "Error"],
                          [[row.get(k) for k in keys] for row in rows]))
    return "".join(sections)


def main():
    args = arguments(stage=True)
    data = args.workspace.resolve() / "data" / args.experiment
    config = load_config(args.config.resolve())
    manifest = verified_manifest(data, config, seed_schedule(config))
    rows = [read_run(data, name, seeds) for name, seeds in manifest["seeds"].items()]
    dest = data / "report"
    dest.mkdir(exist_ok=True)
    with (dest / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    title = f"{config['name']} · workload forecasting"
    kind = "Synthetic CPU traces" if config["input_kind"] == "synthetic" else "Public CPU traces"
    sections = [f"<h1>{escape(title)}</h1>",
                f"<p>{kind} · {escape(manifest['experiment'])} · {escape(manifest['created_utc'])}</p>",
                "<p><a href='runs.csv'>Download run metrics (CSV)</a></p>"]
    comparisons = []
    for row in rows:
        path = data / row["run"] / "evaluation" / "model_comparison.json"
        if row["status"] == "complete" and path.is_file():
            comparisons.extend({"run": row["run"], **item} for item in read_json(path))
    if comparisons:
        with (dest / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=comparisons[0].keys())
            writer.writeheader()
            writer.writerows(comparisons)
        sections.append("<p><a href='model_comparison.csv'>Download test metrics by family and cluster (CSV)</a></p>")
    if rows[0]["status"] == "complete":
        sections.append(main_section(data, args.workspace.resolve() / "model" / args.experiment,
                                     [r for r in comparisons if r["run"] == "main"]))
    else:
        sections += ["<h2>Main run</h2>", details("Execution status", rows[0])]
    sections += [stability_section(rows[1:]), "<h2>Reproduction details</h2>",
                 details("Resolved configuration", config), details("Seeds by run", manifest["seeds"]),
                 details("Execution environment", manifest["environment"]),
                 details("Python source checksums", manifest["code_sha256"])]
    style = """body{font:16px/1.5 system-ui,sans-serif;color:#142833;margin:2.5rem auto;
    max-width:76rem;padding:0 1.25rem}h1,h2{line-height:1.2}h2{margin-top:2.5rem}
    a{color:#07557f}.table{overflow-x:auto;margin:1rem 0}table{border-collapse:collapse;font-size:.9rem}
    th,td{padding:.35rem .65rem;text-align:left;border-bottom:1px solid #cbd6da;white-space:nowrap}
    th{background:#eef4f5}summary{cursor:pointer;color:#154f66}details{margin:.75rem 0}
    pre{padding:.8rem;background:#f4f7f8;overflow:auto}"""
    out = dest / "report.html"
    out.write_text("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                   "<meta name='viewport' content='width=device-width, initial-scale=1'>"
                   f"<title>{escape(title)}</title><style>{style}</style></head><body>" +
                   "".join(sections) + "</body></html>\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
