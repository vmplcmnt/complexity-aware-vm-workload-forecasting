"""Select the VM cohort and write chronological history/target pairs."""
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiment import SPLITS, read_json, stage_context, write_json

STEP = 300


def require_windows(cfg):
    for key in ('history', 'horizon', 'grid_history', 'grid_horizon', 'stride'):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['history'] > cfg['grid_history'] or cfg['horizon'] > cfg['grid_horizon']:
        raise ValueError('The common grid must cover the selected history and horizon')
    if type(cfg['max_history_gap']) is not int or cfg['max_history_gap'] < 0:
        raise ValueError('max_history_gap must be a nonnegative integer')
    if not 0 < cfg['cohort_fraction'] <= 1 or not 0 <= cfg['minimum_duration_hours'] < float('inf'):
        raise ValueError('Invalid cohort fraction or minimum duration')
    suffixes = sorted(set(cfg.get('grid_histories', []) + [cfg['history'], cfg['grid_history']]))
    if any(type(x) is not int or not 0 < x <= cfg['grid_history'] for x in suffixes):
        raise ValueError('Invalid common-grid history lengths')
    return np.array(suffixes)


def calendar(trace, fractions):
    splits = [Decimal(str(x)) for x in fractions]
    if len(splits) != 3 or sum(splits) != 1 or min(splits) <= 0:
        raise ValueError('Expected three positive split fractions summing to one')
    start = trace['first_timestamp'] // STEP * STEP
    end = ((trace['last_timestamp'] + 2 * STEP - 1) // STEP + 1) * STEP
    length = (end - start) // STEP
    edges = [start, start + int(length * splits[0]) * STEP,
             start + int(length * (splits[0] + splits[1])) * STEP, end]
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Trace is too short for the requested chronological split')
    return {s: [lo, hi] for s, lo, hi in zip(SPLITS, edges[:-1], edges[1:])}


def choose_cohort(source, out, summary, stats, cfg, seed):
    observed = stats['count'] > 0
    interval_ok = observed & stats['regular'] if summary['dataset'] == 'azure' else observed
    eligible = interval_ok & ((stats['last'] - stats['first']) >= cfg['minimum_duration_hours'] * 3600)
    selected = eligible.copy()
    count = int(Decimal(str(cfg['cohort_fraction'])) * int(eligible.sum()))
    if not count:
        raise ValueError('No VMs retained. Check the duration, interval and sampling settings.')
    if count < eligible.sum():
        ranked = []
        with (source / 'vms.csv').open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                i = int(row['code'])
                if eligible[i]:
                    vm = row['source_id']
                    key = json.dumps([seed, vm], ensure_ascii=False, separators=(',', ':')).encode()
                    ranked.append((hashlib.sha256(key).digest(), vm, i))
        ranked.sort()
        selected[:] = False
        selected[[v[2] for v in ranked[:count]]] = True
    with (source / 'vms.csv').open(newline='', encoding='utf-8') as stream, \
            (out / 'cohort.csv').open('w', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(stream)
        writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if selected[int(row['code'])])
    counts = {'observed': int(observed.sum()), 'after_interval': int(interval_ok.sum()),
              'after_duration': int(eligible.sum()), 'selected': int(selected.sum())}
    return np.flatnonzero(selected), counts


def series(records):
    available = records['timestamp'] + STEP
    grid = (available + STEP - 1) // STEP
    keep = np.r_[grid[:-1] != grid[1:], True]
    base = int(grid[0])
    size = int(grid[-1] - base + 1)
    cells = grid[keep] - base
    x = np.full(size, np.nan, np.float32)
    values = records['cpu'][keep]
    with np.errstate(over='ignore'):
        x[cells] = values
    if np.any(np.isfinite(values) & ~np.isfinite(x[cells])):
        raise OverflowError('A finite CPU value is outside float32 range')
    av = np.full(size, -1, np.int64)
    av[cells] = available[keep]
    return x, av, base * STEP


def select_windows(x, av, t0, bounds, cfg, suffixes):
    lo, hi = bounds
    start = max(0, (lo - t0) // STEP)
    end = max(0, (hi - t0) // STEP)
    x, av = x[start:end], av[start:end]
    gh, gf = cfg['grid_history'], cfg['grid_horizon']
    starts = np.arange(0, max(0, len(x) - gh - gf + 1), cfg['stride'], dtype=np.int64)
    ends = starts + gh
    finite = np.isfinite(x)
    boundary = finite & ((av < lo + STEP) | (av >= hi))
    observed = finite & ~boundary
    positions = np.arange(len(x), dtype=np.int64)
    previous = np.maximum.accumulate(np.where(observed, positions, -len(x) - 1))
    long_gap = ~observed & (positions - previous > cfg['max_history_gap'])
    def contains(mask, left, right):
        prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
        return prefix[right] != prefix[left]
    keep = observed[ends[:, None] - suffixes].all(axis=1)
    keep &= ~contains(long_gap, starts, ends) & ~contains(~observed, ends, ends + gf)
    keep &= ~contains(boundary, starts, ends + gf)
    return x, previous, ends[keep], t0 + start * STEP


def selected_series(source, stats, vm_ids, chosen, part_size):
    last_part = None
    for code in chosen:
        part = int(code) // part_size
        if part != last_part:
            rows = np.load(source / f'{part}.npy', mmap_mode='r', allow_pickle=False)
            last_part = part
        first, length = stats['offset'][code], stats['count'][code]
        yield int(vm_ids[code]), series(rows[first:first + length])


def build(ctx, out):
    cfg = ctx.config['windows']
    suffixes = require_windows(cfg)
    source = ctx.data / 'traces'
    trace = read_json(source / 'summary.json')
    if trace['dataset'] != ctx.config['dataset']:
        raise ValueError('Trace dataset differs from selected profile')
    stats = np.load(source / 'vm_stats.npy', mmap_mode='r', allow_pickle=False)
    vm_ids = np.load(source / 'vm_ids.npy', mmap_mode='r', allow_pickle=False)
    chosen, filters = choose_cohort(source, out, trace, stats, cfg, ctx.seeds['cohort'])
    bounds = calendar(trace, cfg['split_fractions'])
    h, f = cfg['history'], cfg['horizon']
    totals = dict.fromkeys(SPLITS, 0)
    vms = dict.fromkeys(SPLITS, 0)
    maps, cursor = {}, dict.fromkeys(SPLITS, 0)
    for materialize in (False, True):
        for vm, (x, av, t0) in selected_series(source, stats, vm_ids, chosen, trace['partition_size']):
            for split, bound in bounds.items():
                values, previous, ends, split_t0 = select_windows(x, av, t0, bound, cfg, suffixes)
                n = len(ends)
                if not n:
                    continue
                if not materialize:
                    totals[split] += n
                    vms[split] += 1
                    continue
                X, Y, ids = maps[split]
                for block in range(0, n, 2048):
                    forecast = ends[block:block + 2048]
                    dest = slice(cursor[split], cursor[split] + len(forecast))
                    X[dest] = values[previous[forecast[:, None] - h + np.arange(h)]]
                    Y[dest] = values[forecast[:, None] + np.arange(f)]
                    ids[dest, 0] = vm
                    ids[dest, 1] = split_t0 + (forecast - 1) * STEP
                    cursor[split] = dest.stop
        if not materialize:
            for split, n in totals.items():
                if n == 0:
                    raise ValueError(f'No admissible {split} windows in the selected cohort')
                directory = out / split
                directory.mkdir()
                maps[split] = [np.lib.format.open_memmap(directory / file, mode='w+', dtype=dtype, shape=(n, width))
                               for file, width, dtype in [('X.npy', h, 'float32'), ('Y.npy', f, 'float32'),
                                                           ('ids.npy', 2, 'int64')]]
    if cursor != totals:
        raise RuntimeError('Window counts changed during export')
    hashes = {}
    for split, arrays in maps.items():
        for array in arrays:
            array.flush()
        with (out / split / 'ids.npy').open('rb') as stream:
            hashes[split] = hashlib.file_digest(stream, 'sha256').hexdigest()
    with (out / 'cohort.csv').open('rb') as stream:
        cohort_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    write_json(out / 'summary.json', {'dataset': trace['dataset'], 'filters': filters, 'split_bounds': bounds,
               'window_counts': totals, 'vm_counts': vms, 'window_sha256': hashes, 'cohort_sha256': cohort_hash,
               'id_columns': ['vm_id', 'forecast_origin_seconds'], 'step_seconds': STEP, 'settings': cfg})


if __name__ == '__main__':
    with stage_context(2) as context:
        with TemporaryDirectory(dir=context.data) as tmp:
            build(context, Path(tmp))
            Path(tmp).rename(context.data / 'windows')
