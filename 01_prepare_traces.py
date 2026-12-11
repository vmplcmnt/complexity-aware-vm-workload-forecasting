"""Read the original CPU archives into indexed, disk-backed VM traces."""
import csv
import gzip
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv

from experiment import stage_context, write_json

OBS = np.dtype([('code', '<u4'), ('timestamp', '<i8'), ('cpu', '<f8')])
CPU = ['timestamp', 'vm id', 'min cpu', 'max cpu', 'avg cpu']
CATEGORIES = {'Interactive', 'Delay-insensitive', 'Unknown'}


def inventory(path):
    with path.open('rb') as raw:
        return {'file': path.name, 'bytes': path.stat().st_size,
                'sha256': hashlib.file_digest(raw, 'sha256').hexdigest()}


def azure_layout(directory):
    schema = directory / 'schema.csv'
    with schema.open(encoding='utf-8-sig', newline='') as stream:
        fields = list(csv.DictReader(stream))
    def columns(table):
        rows = [r for r in fields if r['filepattern'].startswith(table + '/')]
        rows.sort(key=lambda r: int(r['field_number']))
        if [int(r['field_number']) for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f'Invalid field order for {table}')
        return [r['content'].strip() for r in rows]
    vm_columns = columns('vmtable')
    if columns('vm_cpu_readings') != CPU or not {'vm id', 'vm category'} <= set(vm_columns):
        raise ValueError('Unrecognised Azure V2 schema')
    parts = [directory / f'trace_data_vm_cpu_readings_vm_cpu_readings-file-{k}-of-195.csv.gz'
             for k in range(1, 196)]
    actual = set(directory.glob('*vm_cpu_readings-file-*-of-*.csv.gz'))
    if actual != set(parts):
        missing = [p.name for p in parts if p not in actual]
        extra = sorted(p.name for p in actual.difference(parts))
        raise ValueError(f'Expected Azure CPU parts 1–195. Missing {missing}. Unexpected {extra}.')
    return schema, vm_columns, parts


def arrow_batches(path, all_columns, types):
    with gzip.open(path, 'rb') as raw:
        with arrow_csv.open_csv(raw,
                read_options=arrow_csv.ReadOptions(column_names=all_columns, block_size=32 * 1024**2),
                convert_options=arrow_csv.ConvertOptions(column_types=types, include_columns=list(types))) as reader:
            yield from reader


def azure_metadata(path, columns):
    names, classes = [], []
    for batch in arrow_batches(path, columns, {'vm id': pa.string(), 'vm category': pa.string()}):
        names.extend(batch.column('vm id').to_pylist())
        values = batch.column('vm category').to_pylist()
        if set(values).difference(CATEGORIES):
            raise ValueError('Unknown category in Azure VM table')
        classes.extend(values)
    return names, classes


def azure_rows(paths, code_for):
    previous_time = -1
    for path in paths:
        rows = 0
        for batch in arrow_batches(path, CPU, {'vm id': pa.string(), 'timestamp': pa.int64(), 'avg cpu': pa.float64()}):
            timestamps = batch.column('timestamp')
            if timestamps.null_count:
                raise ValueError(f'Missing timestamp in {path.name}')
            t = timestamps.to_numpy()
            if len(t) and (t[0] < previous_time or np.any(t[1:] < t[:-1]) or np.any(t % 300)):
                raise ValueError(f'Invalid Azure measurement time in {path.name}')
            if len(t):
                previous_time = t[-1]
            encoded = batch.column('vm id').dictionary_encode()
            lookup = np.fromiter((code_for[name] for name in encoded.dictionary.to_pylist()),
                                 dtype=np.uint32, count=len(encoded.dictionary))
            if encoded.null_count:
                raise ValueError(f'Missing VM identifier in {path.name}')
            codes = lookup[encoded.indices.to_numpy()]
            yield codes, t, batch.column('avg cpu').to_numpy(zero_copy_only=False)
            rows += len(t)
        if not rows:
            raise ValueError(f'Empty Azure CPU shard: {path.name}')


def gwa_members(archive):
    paths = sorted(p for p in archive.namelist() if p.startswith('fastStorage/') and p.endswith('.csv'))
    names = [Path(p).stem for p in paths]
    if not paths or len(set(names)) != len(names):
        raise ValueError('Expected one FastStorage CSV per VM')
    return names, paths


def gwa_rows(archive, paths, code_for):
    for path in paths:
        with archive.open(path) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
            rows = csv.reader(stream, delimiter=';')
            fields = [s.strip() for s in next(rows)]
            time_col, cpu_col = fields.index('Timestamp [ms]'), fields.index('CPU usage [%]')
            times, values = [], []
            for row in rows:
                if row:
                    times.append(int(row[time_col]))
                    values.append(float(row[cpu_col].strip() or 'nan'))
        if not times:
            raise ValueError(f'Empty GWA trace: {path}')
        if min(times) < 0 or max(times) >= 10**11:
            raise ValueError(f'Expected Unix seconds under the Timestamp [ms] header in {path}')
        yield np.full(len(times), code_for[Path(path).stem], dtype=np.uint32), times, values


def vm_index(directory, trace, names, categories):
    ids = np.fromiter((int.from_bytes(hashlib.sha256(json.dumps(
        ['vm-id-v1', trace, s], ensure_ascii=False, separators=(',', ':')).encode()).digest()[:8], 'big')
        & ((1 << 63) - 1) for s in names), dtype=np.int64, count=len(names))
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if not len(ids) or np.any(sorted_ids[1:] == sorted_ids[:-1]) or '' in names:
        raise ValueError('Empty or duplicate VM identifier, or VM hash collision')
    np.save(directory / 'vm_ids.npy', sorted_ids)
    code_for = {}
    with (directory / 'vms.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['code', 'vm_id', 'source_id', 'category'])
        for code, index in enumerate(order):
            code_for[names[index]] = code
            writer.writerow([code, ids[index], names[index], categories[index]])
    return code_for


def partition_rows(directory, batches, size):
    with ExitStack() as stack:
        handles = {}
        for codes, times, values in batches:
            obs = np.empty(len(codes), dtype=OBS)
            obs['code'], obs['timestamp'], obs['cpu'] = codes, times, values
            group = codes // size
            order = np.argsort(group, kind='stable')
            sorted_group = group[order]
            for idx in np.split(order, np.flatnonzero(sorted_group[1:] != sorted_group[:-1]) + 1):
                if not len(idx):
                    continue
                number = int(group[idx[0]])
                if number not in handles:
                    handles[number] = stack.enter_context((directory / f'{number}.bin').open('wb'))
                obs[idx].tofile(handles[number])
    return sorted(handles)


def index_partitions(directory, parts, vm_count, dataset):
    dtype = [('offset', '<i8'), ('count', '<i8'), ('first', '<i8'), ('last', '<i8'), ('regular', '?')]
    stats = np.zeros(vm_count, dtype=dtype)
    for part in parts:
        source = directory / f'{part}.bin'
        raw = np.fromfile(source, dtype=OBS)
        order = np.lexsort((raw['timestamp'], raw['code']))
        rows = raw[order]
        del raw, order
        t, code = rows['timestamp'], rows['code']
        if dataset == 'azure':
            dup = (t[1:] == t[:-1]) & (code[1:] == code[:-1])
            if dup.any():
                a, b = rows['cpu'][1:][dup], rows['cpu'][:-1][dup]
                if not np.all((a == b) | (np.isnan(a) & np.isnan(b))):
                    raise ValueError('Conflicting Azure CPU readings for one VM and timestamp')
                rows = rows[np.r_[True, ~dup]]
                t, code = rows['timestamp'], rows['code']
        starts = np.r_[0, np.flatnonzero(code[1:] != code[:-1]) + 1]
        stops = np.r_[starts[1:], len(rows)]
        distinct = code[starts]
        stats['offset'][distinct], stats['count'][distinct] = starts, stops - starts
        stats['first'][distinct], stats['last'][distinct] = t[starts], t[stops - 1]
        delta = np.diff(t)
        bad = np.r_[False, (code[1:] == code[:-1]) & ((delta < 296) | (delta > 304))]
        stats['regular'][distinct] = (stops - starts >= 2) & ~np.logical_or.reduceat(bad, starts)
        np.save(directory / f'{part}.npy', rows)
        source.unlink()
    np.save(directory / 'vm_stats.npy', stats)
    return stats[stats['count'] > 0]


def prepare(ctx, directory):
    dataset = ctx.config['dataset']
    raw_dir = ctx.root / ctx.config['raw_dir']
    with ExitStack() as stack:
        if dataset == 'azure':
            schema, columns, parts = azure_layout(raw_dir)
            vm_file = raw_dir / 'trace_data_vmtable_vmtable.csv.gz'
            names, categories = azure_metadata(vm_file, columns)
            inputs = [schema, vm_file, *parts]
        else:
            inputs = [raw_dir / 'gwa_t_12_fastStorage.zip']
            archive = stack.enter_context(ZipFile(inputs[0]))
            names, paths = gwa_members(archive)
            categories = ['FastStorage'] * len(names)
        codes = vm_index(directory, 'azure_v2' if dataset == 'azure' else 'bitbrains_faststorage_indexed', names, categories)
        vm_count = len(codes)
        del names, categories
        size = max(1, (vm_count + 127) // 128)
        rows = azure_rows(parts, codes) if dataset == 'azure' else gwa_rows(archive, paths, codes)
        numbers = partition_rows(directory, rows, size)
    stats = index_partitions(directory, numbers, vm_count, dataset)
    if not len(stats):
        raise ValueError('No measurements in the input trace')
    write_json(directory / 'summary.json', {'dataset': dataset, 'archives': [inventory(p) for p in inputs],
               'partition_size': size, 'metadata_vms': vm_count, 'observed_vms': len(stats),
               'readings': int(stats['count'].sum()), 'first_timestamp': int(stats['first'].min()),
               'last_timestamp': int(stats['last'].max()), 'timestamp_unit': 'seconds', 'cpu_unit': 'percent'})


if __name__ == '__main__':
    with stage_context(1) as context:
        with TemporaryDirectory(dir=context.data) as tmp:
            prepare(context, Path(tmp))
            Path(tmp).rename(context.data / 'traces')
