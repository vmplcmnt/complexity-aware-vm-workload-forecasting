# Complexity-aware VM workload forecasting

This project implements the Azure A2 and GWA G1 examples from *Complexity-Aware Virtual Machine Workload Forecasting: Combining Statistical Clustering and Adaptive Model Selection* by Mikita Syravatnikau and Vadimas Starikovičius. Given recent VM CPU history, it compares global predictors with a route that selects one predictor per workload cluster. Two history features determine the cluster assignment — mean squared deviation from a moving-average baseline and the rate of distinct positive or negative spikes. The experiment selects the lowest estimated inference cost within a validation error tolerance, freezes the choice for testing, and measures complete-pipeline inference time.

## Installation

Use Python 3.11 or newer. From the repository root, create a virtual environment and install the dependencies. The supplied profiles use CPU execution.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Download the public data

The experiments use five-minute CPU measurements from Microsoft Azure VM Traces V2 and the GWA-T-12 BitBrains FastStorage trace. Download **167.14 GB** in total. The sizes below cover the original downloads. Allow additional disk space for intermediate data and fitted models.

| Dataset | Files to download | Download size |
| --- | --- | ---: |
| Microsoft Azure V2 | All 195 CPU parts, the VM table and the schema | 167.004 GB |
| GWA-T-12 BitBrains | FastStorage ZIP archive | 0.134 GB |

GB denotes 1,000,000,000 bytes. Keep the original filenames and compression. All paths below are relative to the repository root.

### Microsoft Azure V2

Use the official file list to download all 195 files named `trace_data_vm_cpu_readings_vm_cpu_readings-file-{k}-of-195.csv.gz`, where `{k}` runs from `1` through `195` without leading zeros. Save them under `dataset/raw/azure/`. [Official Azure V2 file list](https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/AzurePublicDatasetLinksV2.txt)

Save these two files in the same directory. The VM table supplies the workload category for each VM, and the schema identifies the fields in the raw files. [Download the VM table](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vmtable_vmtable.csv.gz) · [Download the schema](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/schema.csv)

```text
dataset/raw/azure/
  schema.csv
  trace_data_vmtable_vmtable.csv.gz
  trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz
  ...
  trace_data_vm_cpu_readings_vm_cpu_readings-file-195-of-195.csv.gz
```

The 197 Azure files total 167,004,052,005 bytes. [Microsoft Azure V2 release](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-v2)

### GWA-T-12 BitBrains

Download the FastStorage archive (134,047,207 bytes) and place it at the path shown below. This trace contains measurements for 1,250 VMs. [Download FastStorage](https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip) · [GWA-T-12 dataset description](https://atlarge-research.com/gwa-t-12/)

```text
dataset/raw/gwa/gwa_t_12_fastStorage.zip
```

Bitbrains IT Services provided the trace through the Grid Workloads Archive. The source publication is *Statistical Characterization of Business-Critical Workloads Hosted in Cloud Datacenters* by Siqi Shen, Vincent van Beek and Alexandru Iosup (CCGrid 2015). [Source paper](https://atlarge-research.com/pdfs/2015-shen-statistical.pdf)

## Run experiment

Choose the command for the dataset you have placed in `dataset/raw/`. Each command creates a new experiment with one main run and 25 additional full runs by default. Omit `--experiment` to generate a fresh timestamped identifier. Use `--workspace PATH` to locate the raw files and all output on another disk. Use the same workspace argument on every command for that experiment.

```sh
python run_experiment.py --config config/azure_a2_all_models.json --experiment azure-all-models
python run_experiment.py --config config/gwa_g1_all_models.json --experiment gwa-all-models
```

| Profile | History / horizon | Window stride | Moving-average width / spike threshold / clusters | Routing objective | CPU batch for selection / direct timing |
| --- | --- | ---: | --- | --- | --- |
| Azure A2 | 144 / 3 samples (12 h / 15 min) | 72 | 4 / 10 pp / 3 | MAE within 5% of the best global validation MAE | 32 / 64 |
| GWA G1 | 144 / 24 samples (12 h / 2 h) | 18 | 10 / 2.5 pp / 2 | RMSE within 2% of the best global validation RMSE | 32 / 32 |

Both profiles require at least 240 hours per VM. Azure checks sampling-interval regularity and selects 30% of eligible VMs by a seeded SHA-256 ranking. GWA retains all VMs passing its duration filter. Windows stay within chronological train/validation/test blocks at 60/20/20. MAE and RMSE are measured in CPU percentage points (pp).

The full comparison on both datasets includes Persistence, Moving Average, Simple Exponential Smoothing (SES), Seasonal Naive, additive Holt–Winters, OLS, Ridge, MLP, stacked LSTM, DLinear and the local PatchTST variant. Each family has a global predictor and one expert per cluster. The training step selects the settings for each scope on validation. The test table compares the resulting global and specialist forecasts on identical windows. [Full candidate grid](config/predictors_all.json)

The grid includes three moving-average widths, six SES coefficients, six Ridge penalties, six MLP optimiser settings, two learning rates each for LSTM and DLinear, two PatchTST architectures, and 36 Holt–Winters settings. GWA compares seasonal-naive periods of 6, 12 and 24 samples. The expanded Azure profile uses the paper's periods of 144 and 288 samples when the input history covers them. At A2's 144-sample history, the 144-sample period is eligible. The archived Azure 288-sample seasonal baseline used a 288-sample history.

For the original routing pools and their fixed predictor settings, use `config/azure_a2.json` (nine families) or `config/gwa_g1.json` (eleven families). The expanded Azure pool also includes the seasonal baselines evaluated separately in the study. The expanded profiles search more settings, which can change the validation reference and selected route.

## Configure the experiment

Copy a profile within `config/` and give the new experiment its own identifier. The profile's `predictor_config` resolves relative to that JSON file. Its optional `predictors` object overrides fields from the referenced predictor configuration. An entry in `predictors.settings` replaces that family's grid and preserves the other families' grids.

| Configuration fields | Effect |
| --- | --- |
| `windows.history`, `horizon`, `stride`, `cohort_fraction` | Set the history length, forecast horizon, step between forecast origins and fraction of eligible VMs. The `grid_history`, `grid_histories` and `grid_horizon` fields define the common origins retained across window sizes. |
| `clustering.mab_width`, `gamma`, `k` | Set the even moving-average width, spike threshold and number of clusters. Training windows supply the scaling statistics and cluster centres. |
| `predictors.families`, `settings`, `epochs`, `device` | Choose models, hyperparameters, training budget and training device. The device for timing is set separately in `timing.device`. |
| `routing.metric`, `tolerance` | Choose pooled validation `mae` or `rmse` and the relative error allowance. For example, `0.03` permits a 3% increase. |
| `timing.selection_batch`, `evaluation_batch`, `pool_size`, `warmups`, `passes` | Set the predictor profiling and complete-pipeline timing protocol. |
| `stability_repeats` | Set the number of full runs in addition to the main run. All seed values live in `config/seeds.json`. Add seed pairs there to exceed the supplied schedule of 25 repeats. |
| `storage.retain_repeat_arrays` | Set to `true` to keep the large intermediate arrays for completed repeats. The default is `false`. The main run retains its full artifacts. |

Each stability repeat reads the original archives, rebuilds its windows, independently fits the scaler, clusters, global models and specialists, profiles inference, and selects a route on validation. The VM cohort, forecast windows and timing pools are fixed across runs. Only clustering and training seeds vary. This schedule measures variation of the complete selection procedure. Published fixed-route refits used a different procedure. Reported speedups depend on the execution environment.

## Stages and files

The full-run command starts each stage in a separate Python process. Files from an individual run are under `data/<experiment>/<run>/` and `model/<experiment>/<run>/`. The main run is named `main`, and repeat IDs begin with `repeat_001`.

| Script | Output used by the next stages |
| --- | --- |
| `01_prepare_traces.py` | Archive inventory and disk-backed CPU traces indexed by VM |
| `02_build_windows.py` | Cohort membership, split boundaries, forecast inputs, targets and window IDs |
| `03_fit_clusters.py` | Feature arrays, labels, fitted scaling statistics and ordered cluster centres |
| `04_fit_predictors.py` | Global models, cluster specialists, fit results and validation forecasts |
| `05_profile_predictors.py` | Predictor timing by batch size and estimated routing overhead |
| `06_select_route.py` | Validation reference and lowest-cost admissible global or routed predictor |
| `07_evaluate.py` | Paired errors and inference times for the selected system and reference, plus test accuracy for every global and cluster-specialist family |
| `08_report_results.py` | HTML report, run-level CSV and per-family test comparison CSV |

To invoke a stage separately, use `--config`, `--experiment` and `--run` with the preceding stage artifacts available. For example, after preparing the toy GWA archives, the first two commands below build a fresh standalone main window set. The third rebuilds the report for the completed `demo-gwa` experiment from the small example.

```sh
python 01_prepare_traces.py --config config/synthetic_gwa.json --experiment inspect-gwa --run main
python 02_build_windows.py --config config/synthetic_gwa.json --experiment inspect-gwa --run main
python 08_report_results.py --config config/synthetic_gwa.json --experiment demo-gwa
```

To try a different routing criterion on a completed main run, reuse its saved validation forecasts and timing profiles. This command writes a separate selection under `data/demo-gwa/analyses/mae-3pct/`. The full report and its stability results keep their original configuration.

```sh
python 06_select_route.py analyze --experiment demo-gwa --metric mae --tolerance 0.03 --label mae-3pct
```

The standalone window set is under `data/inspect-gwa/main/windows/`. Use `run_experiment.py` with a fresh ID for a full main run, stability study and report. After a successful repeat, the default storage policy releases its large intermediate arrays and keeps the summaries needed for reporting. Budget disk space for the raw downloads, the complete main run, a repeat in progress, fitted models and report artifacts. Keeping every repeat's arrays increases the storage requirement.

## Read the report

`data/<experiment>/report/report.html` contains the main run's input inventory, cohort and window counts, model settings, candidate scores, selected system and errors. The report shows the estimated selection cost alongside measured inference time per window. It records versions, configuration and seeds. `runs.csv` contains one row per planned run, including status. `model_comparison.csv` gives test MAE and RMSE for the global and specialist predictors of every family in each completed run. The `all` rows pool errors over forecast windows and horizon steps. The cluster rows show both predictors on the same cluster. Negative percentage changes mean that the specialists had lower error.

For stability, the report gives the mean, sample standard deviation and range of both systems' absolute metrics and of their paired relative changes. It also shows route frequencies and tolerance attainment. The main run has its own row. Negative relative changes indicate lower error or shorter inference time than the global reference. If the selected system is the global reference itself, both timing columns share the same measurement. For execution diagnostics, consult each run's `status.json` and the full-run command's `execution.log`.
