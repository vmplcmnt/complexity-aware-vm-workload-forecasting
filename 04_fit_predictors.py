import itertools
import os
import time

import numpy as np
from threadpoolctl import threadpool_limits

from experiment import stage_context, write_json
from forecasting import FAMILIES, LINEAR, NEURAL, Predictor, model_folder, predict


def settings_grid(value):
    if isinstance(value, dict):
        keys = list(value)
        return [dict(zip(keys, row)) for row in itertools.product(*(value[key] for key in keys))]
    return value


def reduce_design(x, y, indices):
    reduced = None
    for start in range(0, len(indices), 8192):
        selected = indices[start:start + 8192]
        histories = x[selected].astype(np.float64) / 100.
        targets = y[selected].astype(np.float64) / 100.
        block = np.column_stack((np.ones(len(selected)), histories, targets))
        if reduced is not None:
            block = np.vstack((reduced, block))
        reduced = np.linalg.qr(block, mode='r')
    return reduced


def linear_weights(reduced, history, n_rows, alpha):
    design, target = reduced[:, :history + 1], reduced[:, history + 1:]
    if alpha < 0:
        raise ValueError('Ridge alpha must be nonnegative.')
    if alpha:
        penalty = np.diag(np.r_[0., np.full(history, np.sqrt(alpha))])
        design = np.vstack((design, penalty))
        target = np.vstack((target, np.zeros((history + 1, target.shape[1]))))
    cutoff = np.finfo(np.float64).eps * max(n_rows, history + 1)
    return np.linalg.lstsq(design, target, rcond=cutoff)[0]


def validation_metrics(model, x, y, rows, batch_size, save=None):
    absolute = squared = 0.
    for start in range(0, len(rows), batch_size):
        subset = rows[start:start + batch_size]
        forecasts = predict(model, x[subset], batch_size=batch_size)
        residual = np.asarray(forecasts, dtype=np.float64) - y[subset]
        absolute += np.abs(residual).sum()
        squared += np.square(residual).sum()
        if save is not None:
            save[start:start + len(subset)] = forecasts
    if not len(rows):
        return {'mae': None, 'mse': None, 'rmse': None}
    count = len(rows) * model.horizon
    return {'mae': float(absolute / count), 'mse': float(squared / count), 'rmse': float(np.sqrt(squared / count))}


def train_network(model, cfg, train, validation, train_ids, valid_ids, seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from neural_models import make_network

    torch.manual_seed(seed)
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    network = make_network(model.family, model.history, model.horizon, model.settings).to(model.device)
    model.weights = network
    optimizer_class = torch.optim.AdamW if model.family == 'patchtst' else torch.optim.Adam
    optimizer = optimizer_class(network.parameters(), lr=model.settings['lr'], weight_decay=model.settings['weight_decay'])
    best_state, best_score, best_epoch = None, float('inf'), 0
    history = []
    batch = cfg['batch_size']
    for epoch in range(1, cfg['epochs'] + 1):
        network.train()
        order = rng.permutation(train_ids)
        squared = 0.
        for start in range(0, len(train_ids), batch):
            selected = order[start:start + batch]
            x = torch.from_numpy(train[0][selected] / np.float32(100.)).to(model.device)
            y = torch.from_numpy(train[1][selected] / np.float32(100.)).to(model.device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(network(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            squared += float(loss.detach()) * len(selected)
        network.eval()
        metrics = validation_metrics(model, *validation, valid_ids, batch)
        score = metrics[cfg['checkpoint_metric']]
        history.append({'epoch': epoch, 'training_mse_fraction': squared / len(order), **metrics})
        if score is None:
            best_epoch = epoch
        elif score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        elif epoch - best_epoch >= cfg['patience']:
            break
    if best_state is not None:
        network.load_state_dict(best_state)
    return best_epoch, history


def fit_family(ctx, cfg, family, scope, train, validation, train_ids, valid_ids, reduced):
    options = settings_grid(cfg['settings'][family])
    if family in ('seasonal_naive', 'holt_winters'):
        history = train[0].shape[1]
        cycles = 2 if family == 'holt_winters' else 1
        options = [opt for opt in options if 0 < opt['period'] <= history // cycles]
        if not options:
            raise ValueError(f'No {family} period fits {cycles} complete cycle(s) in {history} samples.')
    if not options:
        raise ValueError(f'The {family} settings grid is empty.')
    if not len(valid_ids):
        options = options[:1]
    best, best_score = None, float('inf')
    batch = cfg['batch_size'] if family in NEURAL else 4096
    start_time = time.monotonic()
    trials = []
    for settings in options:
        model = Predictor(family, train[0].shape[1], train[1].shape[1], settings, device=cfg['device'])
        epoch, history = None, []
        if family in LINEAR:
            model.weights = linear_weights(reduced, model.history, len(train_ids), settings.get('alpha', 0.))
        elif family in NEURAL:
            epoch, history = train_network(model, cfg, train, validation, train_ids, valid_ids, ctx.seeds['training'])
        metrics = validation_metrics(model, *validation, valid_ids, batch)
        score = metrics[cfg['checkpoint_metric']]
        trials.append({'settings': settings, 'validation': metrics, 'best_epoch': epoch, 'epochs': history})
        if best is None or score < best_score:
            best, best_score = (model, epoch, len(history), metrics), score
    model, epoch, epochs_run, metrics = best
    folder = model_folder(ctx.model, scope, family)
    folder.mkdir(parents=True, exist_ok=True)
    if family in NEURAL:
        import torch
        torch.save(model.weights.state_dict(), folder / 'weights.pt')
    elif family in LINEAR:
        np.save(folder / 'coefficients.npy', model.weights, allow_pickle=False)
    result = {'family': family, 'scope': scope, 'history': model.history, 'horizon': model.horizon,
              'settings': model.settings, 'train_windows': len(train_ids), 'validation_windows': len(valid_ids),
              'validation_mae': metrics['mae'], 'validation_rmse': metrics['rmse'],
              'best_epoch': epoch, 'epochs_run': epochs_run, 'settings_tested': len(options),
              'selection_metric': cfg['checkpoint_metric'], 'fit_seconds': time.monotonic() - start_time}
    write_json(folder / 'model.json', result)
    write_json(folder / 'trials.json', trials)
    path = ctx.data / 'predictions' / f'{scope}__{family}.npy'
    forecasts = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(len(valid_ids), model.horizon))
    validation_metrics(model, *validation, valid_ids, batch, save=forecasts)
    return result


def fit_predictors(ctx):
    cfg = ctx.config['predictors']
    families = cfg['families']
    if not families or len(set(families)) != len(families) or set(families) - FAMILIES:
        raise ValueError('Select a nonempty list of unique supported predictor families.')
    if min(cfg['epochs'], cfg['batch_size'], cfg['patience'], cfg['threads']) < 1:
        raise ValueError('Training counts must all be positive.')
    if cfg['checkpoint_metric'] not in {'mae', 'mse', 'rmse'}:
        raise ValueError('Unknown validation checkpoint metric.')
    splits = ('train', 'validation')
    data = [tuple(np.load(ctx.data / 'windows' / split / f'{name}.npy', mmap_mode='r') for name in ('X', 'Y'))
            for split in splits]
    labels = [np.load(ctx.data / 'features' / f'{split}_labels.npy') for split in splits]
    (ctx.data / 'predictions').mkdir(parents=True, exist_ok=True)
    results = []
    with threadpool_limits(limits=cfg['threads']):
        for index in range(-1, ctx.config['clustering']['k']):
            scope = 'global' if index == -1 else f'cluster_{index}'
            train_ids, valid_ids = [np.arange(len(label)) if index == -1 else np.flatnonzero(label == index)
                                    for label in labels]
            if not len(train_ids):
                raise ValueError(f'No training windows in {scope}.')
            reduced = reduce_design(*data[0], train_ids) if LINEAR.intersection(families) else None
            for family in families:
                results.append(fit_family(ctx, cfg, family, scope, *data, train_ids, valid_ids, reduced))
    write_json(ctx.data / 'predictions' / 'summary.json', {'candidates': results})


if __name__ == '__main__':
    with stage_context(4) as context:
        fit_predictors(context)
