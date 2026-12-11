"""Measure direct predictor and routing overhead costs on synthetic CPU histories."""
import numpy as np

from clustering import assign_clusters, load_clusterer
from experiment import stage_context, write_json
from forecasting import load_predictor, predict
from routing import groups, labels, measured, timing_threads, window_array


def synthetic_histories(size, history, seed):
    rng = np.random.default_rng(seed)
    parameters = np.array([[0.4, 0.08, 0], [3, 1, 0.003], [12, 4, 0.015], [20, 9, 0.05]])
    amplitude, sigma, probability = parameters[rng.integers(0, 4, size=size)].T
    level = rng.uniform(10, 70, size)
    trend = rng.uniform(-0.025, 0.025, size)
    phase = rng.uniform(0, 2 * np.pi, size)
    frequency = 2 * np.pi / rng.choice([24, 72, 144, 288], size=size)
    noise = np.zeros(size)
    result = np.empty((size, history), dtype=np.float32)
    start = max(0, 288 - history)
    for t in range(start + history):
        noise = 0.65 * noise + sigma * rng.standard_normal(size)
        burst = (rng.random(size) < probability) * rng.uniform(-35, 35, size)
        if t >= start:
            values = level + trend * t + amplitude * np.sin(frequency * t + phase) + noise + burst
            result[:, t - start] = np.clip(values, 0, 100)
    return result


def benchmark(call, inputs, batch, warmups, passes, device):
    elapsed = []
    for repeat in range(warmups + passes):
        offset = (repeat * batch) % (len(inputs) - batch + 1)
        x = inputs[offset:offset + batch]
        _, duration = measured(lambda: call(x), device)
        if repeat >= warmups:
            elapsed.append(duration)
    return float(np.mean(elapsed))


def profile(ctx):
    timing = ctx.config["timing"]
    batch = timing["selection_batch"]
    passes = timing.get("profile_passes", timing["passes"])
    warmups = timing.get("profile_warmups", timing["warmups"])
    if batch < 1 or passes < 1 or warmups < 0:
        raise ValueError("Invalid benchmark batch size, warm-up count or pass count")
    history = window_array(ctx, "validation", "X").shape[1]
    horizon = window_array(ctx, "validation", "Y").shape[1]
    k = int(labels(ctx, "train").max()) + 1
    x = synthetic_histories(max(8192, batch), history, ctx.seeds["profile"])
    gate = load_clusterer(ctx.model)

    def dispatch_and_assemble(x_batch):
        assignments = assign_clusters(gate, x_batch)
        output = np.empty((len(x_batch), horizon), dtype=np.float32)
        for indices in groups(assignments, k):
            if len(indices):
                subbatch = x_batch[indices]
                output[indices] = subbatch[:, -1:]
        return output

    gate_us = benchmark(dispatch_and_assemble, x, batch, warmups, passes, "cpu") / batch
    sizes = sorted({batch, *(2 ** i for i in range(batch.bit_length()))})
    profiles = {}
    scopes = ["global", *(f"cluster_{j}" for j in range(k))]
    for scope in scopes:
        profiles[scope] = {}
        for family in ctx.config["predictors"]["families"]:
            model = load_predictor(ctx.model, scope, family, timing["device"])
            profiles[scope][family] = {
                str(size): benchmark(lambda a: predict(model, a, batch_size=size),
                                     x, size, warmups, passes, timing["device"])
                for size in sizes
            }
    write_json(ctx.data / "timing" / "profile.json", {
        "selection_batch": batch, "device": timing["device"], "profile_seed": ctx.seeds["profile"],
        "input_pool": len(x), "warmups": warmups, "passes": passes,
        "gate_us_per_window": gate_us, "predictor_batch_us": profiles,
    })


if __name__ == "__main__":
    with stage_context(5) as context:
        with timing_threads(context):
            profile(context)
