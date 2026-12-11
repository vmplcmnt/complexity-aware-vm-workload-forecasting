"""Shared command-line arguments and on-disk experiment layout."""
import argparse
import json
import os
import platform
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")


def read_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
        os.replace(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)


def identifier(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise argparse.ArgumentTypeError("Use letters, numbers, dots, underscores or hyphens.")
    return name


def arguments(*, stage=False):
    parser = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Experiment JSON profile")
    parser.add_argument("--workspace", type=Path, default=ROOT, help="Root containing dataset/, data/ and model/")
    parser.add_argument("--experiment", type=identifier, required=stage, help="Experiment directory name")
    if stage:
        parser.add_argument("--run", type=identifier, default="main", help="main or repeat_001, repeat_002, ...")
    return parser.parse_args()


def load_config(path):
    config = read_json(path)
    predictors = read_json(path.parent / config.pop("predictor_config"))
    overrides = config.get("predictors", {})
    settings = {**predictors["settings"], **overrides.get("settings", {})}
    predictors.update(overrides)
    predictors["settings"] = settings
    config["predictors"] = predictors
    if config["dataset"] not in ("azure", "gwa"):
        raise ValueError("dataset must be azure or gwa")
    if type(config["stability_repeats"]) is not int or config["stability_repeats"] < 0:
        raise ValueError("stability_repeats must be a nonnegative integer")
    if type(config["storage"]["retain_repeat_arrays"]) is not bool:
        raise ValueError("storage.retain_repeat_arrays must be true or false")
    directory = Path(config["raw_dir"])
    if directory.is_absolute() or ".." in directory.parts or directory.parts[:2] != ("dataset", "raw"):
        raise ValueError("raw_dir must be a directory under dataset/raw/")
    return config


def seed_schedule(config):
    registry = read_json(ROOT / "config" / "seeds.json")
    profile = registry["profiles"][config["dataset"]]
    count = config["stability_repeats"]
    if count > len(registry["repeats"]):
        raise ValueError("Provide one entry in config/seeds.json for each requested stability repeat.")
    shared = {**registry["fixed"], **profile["fixed"]}
    schedule = {"main": {**shared, **profile["main"]}}
    for index, seeds in enumerate(registry["repeats"][:count], 1):
        schedule[f"repeat_{index:03d}"] = {**shared, **seeds}
    for role, record in schedule.items():
        if set(record) != set(shared) | {"clustering", "training"}:
            raise ValueError(f"{role}: expected fixed seeds and a clustering/training pair")
        if any(record[key] != value for key, value in shared.items()):
            raise ValueError(f"{role}: only clustering and training seeds may vary")
    pairs = [(value["clustering"], value["training"]) for value in schedule.values()]
    if len(set(pairs)) != len(schedule):
        raise ValueError("Each run needs a distinct clustering and training seed pair.")
    return schedule


@dataclass(frozen=True)
class Context:
    root: Path
    config: dict
    data: Path
    model: Path
    seeds: dict


def environment():
    packages = {}
    for package in ("numpy", "scipy", "pyarrow", "scikit-learn", "torch", "threadpoolctl"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    processor = platform.processor() or platform.machine()
    if sys.platform.startswith("linux"):
        cpu_info = Path("/proc/cpuinfo")
        if cpu_info.is_file():
            for line in cpu_info.read_text().splitlines():
                if line.startswith("model name"):
                    processor = line.split(":", 1)[1].strip()
                    break
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu": processor, "logical_cpus": os.cpu_count(), "packages": packages}


def identity(directory, stage):
    if stage == 2:
        summary = read_json(directory / "windows" / "summary.json")
        archives = read_json(directory / "traces" / "summary.json")["archives"]
        return {"inputs": archives, "cohort": summary["cohort_sha256"], "windows": summary["window_sha256"],
                "split_bounds": summary["split_bounds"]}
    measured = read_json(directory / "evaluation" / "summary.json")["timing"]
    return {split: measured[split]["pool_sha256"] for split in ("validation", "test")}


def register(root, experiment, config, seeds):
    directory = root / "data" / experiment
    if (root / "model" / experiment).exists():
        raise FileExistsError(f"Model directory already exists for {experiment}. Choose a new experiment ID.")
    directory.mkdir(parents=True, exist_ok=False)
    record = {"experiment": experiment, "created_utc": datetime.now(timezone.utc).isoformat(),
              "config": config, "seeds": seeds, "environment": environment(),
              "code_sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in sorted(ROOT.glob("*.py"))}}
    write_json(directory / "experiment.json", record)
    return directory


def verified_manifest(directory, config, seeds):
    record = read_json(directory / "experiment.json")
    if config != record["config"] or seeds != record["seeds"]:
        raise ValueError("The configuration or seed schedule differs from the recorded experiment.")
    return record


def release_repeat_arrays(directory):
    patterns = ("traces/*.npy", "windows/*/X.npy", "windows/*/Y.npy", "features/*.npy", "predictions/*.npy")
    released = 0
    for pattern in patterns:
        for path in directory.glob(pattern):
            released += path.stat().st_size
            path.unlink()
    return released


@contextmanager
def stage_context(number):
    args = arguments(stage=True)
    config = load_config(args.config.resolve())
    seeds = seed_schedule(config)
    root = args.workspace.resolve()
    folder = root / "data" / args.experiment
    if not folder.exists() and number == 1 and args.run == "main":
        register(root, args.experiment, config, seeds)
    verified_manifest(folder, config, seeds)
    if args.run not in seeds:
        raise ValueError(f"{args.run} is outside this profile's seed schedule.")
    if args.run != "main" and read_json(folder / "main" / "status.json")["status"] != "complete":
        raise ValueError("Complete the main run before starting a stability repeat.")
    data = folder / args.run
    model = root / "model" / args.experiment / args.run
    data.mkdir(exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)
    marker = data / ".executing"
    try:
        marker.mkdir()
    except FileExistsError:
        raise RuntimeError(f"A stage is running or was interrupted in {data}. Use a fresh ID after interruption.")
    try:
        path = data / "status.json"
        status = read_json(path) if path.exists() else {"run": args.run, "stages_seconds": {}, "completed_step": 0}
        if status.get("status") in {"failed", "complete"} or number != status["completed_step"] + 1:
            raise ValueError(f"Stage {number} is out of order or this run is closed. Use a fresh experiment ID.")
        stage = Path(sys.argv[0]).name
        start = time.monotonic()
        status.update(status="running", stage=stage)
        write_json(path, status)
        try:
            yield Context(root, config, data, model, seeds[args.run])
            if number in (2, 7) and args.run != "main":
                if identity(data, number) != identity(folder / "main", number):
                    raise ValueError("Raw files, cohort, window identities, split bounds or timing pool differ from main.")
            if number == 7 and args.run != "main" and not config["storage"]["retain_repeat_arrays"]:
                status["released_intermediate_bytes"] = release_repeat_arrays(data)
            status.update(status="complete" if number == 7 else "in progress", completed_step=number)
        except BaseException as error:
            status.update(status="failed", error=f"{stage}: {error}")
            raise
        finally:
            status["stages_seconds"][stage] = round(time.monotonic() - start, 4)
            write_json(path, status)
    finally:
        marker.rmdir()
