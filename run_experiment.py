"""Run one experiment and its independent stability repeats."""
import os
import subprocess
import sys
from datetime import datetime, timezone

from experiment import ROOT, arguments, identifier, load_config, read_json, register, seed_schedule, write_json

STAGES = (
    "01_prepare_traces.py", "02_build_windows.py", "03_fit_clusters.py",
    "04_fit_predictors.py", "05_profile_predictors.py", "06_select_route.py", "07_evaluate.py",
)


def execute_run(name, data, command_args, env):
    directory = data / name
    directory.mkdir()
    for stage in STAGES:
        print(f"{name}  {stage}", flush=True)
        with (directory / "execution.log").open("a", encoding="utf-8") as log:
            log.write(f"\n{stage}\n")
            log.flush()
            result = subprocess.run([sys.executable, str(ROOT / stage), *command_args, "--run", name],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            path = directory / "status.json"
            status = read_json(path) if path.exists() else {"run": name}
            if status.get("status") != "failed":
                with (directory / "execution.log").open("rb") as log:
                    log.seek(max(0, log.seek(0, 2) - 3000))
                    lines = log.read().decode("utf-8", errors="replace").strip().splitlines()
                status.update(status="failed", error=lines[-1] if lines else f"{stage}: exit {result.returncode}")
                write_json(path, status)
            print(f"{name}: {status['error']}. See {directory / 'execution.log'}", file=sys.stderr, flush=True)
            return False
    return True


def main():
    args = arguments()
    config_path = args.config.resolve()
    config = load_config(config_path)
    seeds = seed_schedule(config)
    stamp = datetime.now(timezone.utc)
    experiment = args.experiment or identifier(f"{config['name']}-{stamp:%Y%m%dT%H%M%S%fZ}")
    root = args.workspace.resolve()
    try:
        data = register(root, experiment, config, seeds)
    except FileExistsError:
        raise SystemExit(f"Experiment {experiment} already exists. Choose a new ID.")
    command_args = ["--config", str(config_path), "--workspace", str(root), "--experiment", experiment]
    env = os.environ.copy()
    threads = str(config["predictors"]["threads"])
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = threads
    ok = True
    for run in seeds:
        complete = execute_run(run, data, command_args, env)
        if not complete:
            ok = False
            if run == "main":
                break
    subprocess.run([sys.executable, str(ROOT / "08_report_results.py"), *command_args], check=True, env=env)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
