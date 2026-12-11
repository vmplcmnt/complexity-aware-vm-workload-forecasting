import math
import time

import numpy as np

from clustering import assign_clusters, load_clusterer
from forecasting import NEURAL, load_predictor, predict


def timing_threads(ctx):
    from threadpoolctl import threadpool_limits

    n = ctx.config["predictors"]["threads"]
    if NEURAL.intersection(ctx.config["predictors"]["families"]):
        import torch

        torch.set_num_threads(n)
    return threadpool_limits(limits=n)


def window_array(ctx, split, field):
    return np.load(ctx.data / "windows" / split / (field + ".npy"), mmap_mode="r")


def labels(ctx, split):
    return np.load(ctx.data / "features" / (split + "_labels.npy"), mmap_mode="r")


def synchronize(device):
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)


def measured(call, device):
    synchronize(device)
    start = time.perf_counter_ns()
    result = call()
    synchronize(device)
    return result, (time.perf_counter_ns() - start) / 1000


def groups(assignments, k):
    return [np.flatnonzero(assignments == j) for j in range(k)]


def loss_sums(actual, forecast):
    if actual.shape != forecast.shape:
        raise ValueError(f"Forecast and target shapes differ: {forecast.shape}, {actual.shape}")
    residual = np.subtract(forecast, actual, dtype=np.float64)
    absolute = float(np.abs(residual).sum())
    squared = float(np.square(residual).sum())
    if not math.isfinite(absolute) or not math.isfinite(squared):
        raise ValueError("A forecast or observed target contains non-finite values")
    return absolute, squared


def metrics(absolute, squared, elements):
    return {"mae": absolute / elements, "rmse": math.sqrt(squared / elements)}


def change_percent(value, reference):
    if reference == 0:
        return 0.0 if value == 0 else None
    return (value / reference - 1) * 100


def batch_expectation(batch, share, costs):
    if share == 0:
        return 0.0
    if share == 1:
        return costs[batch] / batch
    sizes = np.arange(1, batch + 1)
    log_p = math.log(share)
    log_q = math.log1p(-share)
    weights = [
        math.exp(math.lgamma(batch + 1) - math.lgamma(n + 1) - math.lgamma(batch - n + 1)
                 + n * log_p + (batch - n) * log_q)
        for n in range(1, batch + 1)
    ]
    measured_sizes = sorted(costs)
    interpolated = np.interp(sizes, measured_sizes, [costs[n] for n in measured_sizes])
    return float(np.dot(weights, interpolated) / batch)


class ForecastSystem:
    def __init__(self, model_dir, choice, device, horizon):
        self.choice = choice
        self.horizon = horizon
        self.gate = load_clusterer(model_dir) if choice["kind"] == "routed" else None
        self.predictors = [load_predictor(model_dir, item["scope"], item["family"], device)
                           for item in choice["models"]]

    def __call__(self, x, batch_size):
        if self.gate is None:
            return predict(self.predictors[0], x, batch_size=batch_size)
        assignments = assign_clusters(self.gate, x)
        output = np.empty((len(x), self.horizon), dtype=np.float32)
        for predictor, indices in zip(self.predictors, groups(assignments, len(self.predictors))):
            if len(indices):
                output[indices] = predict(predictor, x[indices], batch_size=batch_size)
        return output
