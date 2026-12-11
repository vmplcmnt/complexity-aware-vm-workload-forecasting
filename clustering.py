import json
from pathlib import Path

import numpy as np


def history_features(windows, width, threshold):
    histories = np.asarray(windows, dtype=np.float64)
    if histories.ndim != 2 or not (0 < width < histories.shape[1]) or width % 2:
        raise ValueError('The moving-average width must be even, positive and shorter than the history.')
    if threshold < 0:
        raise ValueError('The spike threshold must be nonnegative.')
    padded = np.pad(histories, ((0, 0), (width // 2 - 1, width // 2)), mode='edge')
    moving_average = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1).mean(axis=-1)
    residual = histories - moving_average
    side = (residual > threshold).astype(np.int8) - (residual < -threshold).astype(np.int8)
    starts = np.count_nonzero((side[:, 1:] != 0) & (side[:, 1:] != side[:, :-1]), axis=1)
    spike_rate = (starts + (side[:, 0] != 0)) / histories.shape[1]
    return np.column_stack((np.mean(residual * residual, axis=1), spike_rate))


def transformed(raw):
    return np.column_stack((raw[:, 0], np.sqrt(raw[:, 1])))


def assign_features(clusterer, raw):
    scaled = (transformed(raw) - clusterer['mean']) / clusterer['scale']
    distances = np.sum((scaled[:, None, :] - clusterer['centers']) ** 2, axis=2)
    return np.argmin(distances, axis=1).astype(np.int32)


def load_clusterer(model_dir):
    state = json.loads((Path(model_dir) / 'clusters' / 'clusterer.json').read_text())
    for key in ('mean', 'scale', 'centers'):
        state[key] = np.asarray(state[key], dtype=np.float64)
    return state


def assign_clusters(clusterer, windows):
    labels = np.empty(len(windows), dtype=np.int32)
    for start in range(0, len(windows), 4096):
        block = windows[start:start + 4096]
        raw = history_features(block, clusterer['mab_width'], clusterer['gamma'])
        labels[start:start + len(block)] = assign_features(clusterer, raw)
    return labels
