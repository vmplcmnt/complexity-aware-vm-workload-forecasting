"""Generate small local CPU traces in the public archives' file formats."""
import argparse
import csv
import gzip
import io
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiment import ROOT, read_json


def sample_load(vms, steps, rng):
    series = []
    time = np.arange(steps)
    for vm in range(vms):
        offset = rng.uniform(0, 2 * np.pi)
        noise = rng.normal(size=steps)
        if vm % 3 == 0:
            load = 16 + 4 * np.sin(time / 18 + offset) + noise * 0.3
        elif vm % 3 == 1:
            load = 32 + 15 * np.sin(time / 6 + offset) + 2 * noise
        else:
            burst = (time + vm) % 17 < 3
            load = 38 + 32 * burst + 10 * np.sin(time / 4 + offset) + 8 * noise
        series.append(np.round(np.clip(load, 0, 100), 4))
    return np.array(series)


def write_azure(directory, series):
    vms, steps = series.shape
    vm_fields = ["vm id", "subscription id", "deployment id", "timestamp vm created",
                 "timestamp vm deleted", "max cpu", "avg cpu", "p95 max cpu",
                 "vm category", "vm virtual core count bucket", "vm memory bucket"]
    cpu_fields = ["timestamp", "vm id", "min cpu", "max cpu", "avg cpu"]
    with (directory / "schema.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filepattern", "field_number", "content"])
        for table, fields in [("vm_cpu_readings", cpu_fields), ("vmtable", vm_fields)]:
            for index, field in enumerate(fields, 1):
                writer.writerow([table + "/*", index, field])
    with gzip.open(directory / "trace_data_vmtable_vmtable.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        for vm in range(vms):
            category = ["Delay-insensitive", "Interactive", "Unknown"][vm % 3]
            writer.writerow([vm + 1, 0, 0, 0, (steps - 1) * 300, 100, 30, 95, category, 2, 8])
    for part, indices in enumerate(np.array_split(np.arange(steps), 195), 1):
        name = f"trace_data_vm_cpu_readings_vm_cpu_readings-file-{part}-of-195.csv.gz"
        with gzip.open(directory / name, "wt", newline="") as stream:
            writer = csv.writer(stream)
            for i in indices:
                for vm in range(vms):
                    value = series[vm, i]
                    writer.writerow([i * 300, vm + 1, value, value, value])


def write_gwa(directory, series):
    with ZipFile(directory / "gwa_t_12_fastStorage.zip", "w", ZIP_DEFLATED) as archive:
        for vm, values in enumerate(series, 1):
            with archive.open(f"fastStorage/2013-8/{vm}.csv", "w") as member:
                with io.TextIOWrapper(member, encoding="utf-8", newline="") as out:
                    out.write("Timestamp [ms];\tCPU usage [%]\n")
                    for i, value in enumerate(values):
                        out.write(f"{1376314846 + 300 * i};\t{value}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--dataset", choices=("azure", "gwa", "both"), default="both")
    args = parser.parse_args()
    base = args.workspace.resolve() / "dataset" / "raw" / "synthetic"
    base.mkdir(parents=True, exist_ok=True)
    seed = read_json(ROOT / "config" / "seeds.json")["fixed"]["synthetic"]
    series = sample_load(15, 3000, np.random.default_rng(seed))
    for dataset in (("azure", "gwa") if args.dataset == "both" else (args.dataset,)):
        dest = base / dataset
        if dest.exists():
            raise SystemExit(f"Synthetic trace already exists: {dest}. Use a fresh workspace.")
        temporary = Path(tempfile.mkdtemp(dir=base, prefix="." + dataset + "-"))
        try:
            (write_azure if dataset == "azure" else write_gwa)(temporary, series)
            temporary.rename(dest)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        print(f"{dataset}: {series.shape[0]} VMs, {series.shape[1]} samples per VM, {dest}")


if __name__ == "__main__":
    main()
