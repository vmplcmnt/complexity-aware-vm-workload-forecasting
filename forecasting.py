import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NEURAL = {'mlp', 'lstm', 'dlinear', 'patchtst'}
LINEAR = {'ols', 'ridge'}
FAMILIES = NEURAL | LINEAR | {'persistence', 'moving_average', 'ses', 'seasonal_naive', 'holt_winters'}


@dataclass
class Predictor:
    family: str
    history: int
    horizon: int
    settings: dict
    weights: object = None
    device: str = 'cpu'


def model_folder(model_dir, scope, family):
    return Path(model_dir) / 'predictors' / scope / family


def load_predictor(model_dir, scope, family, device='cpu'):
    folder = model_folder(model_dir, scope, family)
    config = json.loads((folder / 'model.json').read_text())
    model = Predictor(family, config['history'], config['horizon'], config['settings'], device=device)
    if family in NEURAL:
        import torch
        from neural_models import make_network
        model.weights = make_network(family, model.history, model.horizon, model.settings).to(device)
        state = torch.load(folder / 'weights.pt', weights_only=True, map_location=device)
        model.weights.load_state_dict(state)
        model.weights.eval()
    elif family in LINEAR:
        model.weights = np.load(folder / 'coefficients.npy', allow_pickle=False)
    return model


def seasonal_forecast(x, horizon, family, cfg):
    m = cfg['period']
    if m <= 0 or m > x.shape[1]:
        raise ValueError(f'Seasonal period {m} exceeds the available history or is nonpositive.')
    if family == 'seasonal_naive':
        return x[:, -m:][:, np.arange(horizon) % m]
    if 2 * m > x.shape[1]:
        raise ValueError('Holt-Winters needs two complete cycles in the history.')
    x = x.astype(np.float64, copy=False)
    a, b, g = (cfg[key] for key in ('alpha', 'beta', 'seasonal_alpha'))
    level = x[:, :m].mean(axis=1)
    trend = (x[:, m:2*m].mean(axis=1) - level) / m
    seasonal = x[:, :m] - level[:, None]
    for t in range(x.shape[1]):
        j = t % m
        projected = level + trend
        new_level = a * (x[:, t] - seasonal[:, j]) + (1 - a) * projected
        trend = b * (new_level - level) + (1 - b) * trend
        seasonal[:, j] = g * (x[:, t] - projected) + (1 - g) * seasonal[:, j]
        level = new_level
    steps = np.arange(1, horizon + 1)
    return level[:, None] + trend[:, None] * steps + seasonal[:, (x.shape[1] + steps - 1) % m]


def _forecast(model, x):
    family, cfg, horizon = model.family, model.settings, model.horizon
    if family in NEURAL:
        import torch
        with torch.inference_mode():
            tensor = torch.from_numpy(np.asarray(x, dtype=np.float32) / 100).to(model.device)
            return model.weights(tensor).cpu().numpy() * 100
    if family in LINEAR:
        return np.asarray(x, dtype=np.float64) @ model.weights[1:] + model.weights[0] * 100
    if family in {'seasonal_naive', 'holt_winters'}:
        return seasonal_forecast(x, horizon, family, cfg)
    if family == 'persistence':
        level = x[:, -1]
    elif family == 'moving_average':
        if not 0 < cfg['window'] <= x.shape[1]:
            raise ValueError('Invalid moving-average history width.')
        level = x[:, -cfg['window']:].mean(axis=1)
    elif family == 'ses':
        alpha = cfg['alpha']
        level = x[:, 0].astype(np.float64)
        for t in range(1, x.shape[1]):
            level = alpha * x[:, t] + (1 - alpha) * level
    else:
        raise ValueError(f'Unknown predictor family {family!r}.')
    return np.repeat(level[:, None], horizon, axis=1)


def predict(model, x, batch_size=4096):
    if batch_size < 1 or x.ndim != 2 or x.shape[1] != model.history:
        raise ValueError('Prediction requires a compatible history matrix and a positive batch size.')
    result = np.empty((len(x), model.horizon), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        raw = _forecast(model, x[start:start + batch_size])
        if not np.isfinite(raw).all():
            raise FloatingPointError(f'Non-finite {model.family} prediction.')
        result[start:start + batch_size] = np.clip(raw, 0, 100)
    return result
