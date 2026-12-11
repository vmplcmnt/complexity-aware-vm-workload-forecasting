import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from clustering import assign_features, history_features, load_clusterer, transformed
from experiment import stage_context, write_json


def fit_clusters(ctx):
    cfg = ctx.config['clustering']
    out = ctx.data / 'features'
    out.mkdir(parents=True, exist_ok=True)
    folder = ctx.model / 'clusters'
    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ('train', 'validation', 'test'):
        windows = np.load(ctx.data / 'windows' / split / 'X.npy', mmap_mode='r')
        raw = np.lib.format.open_memmap(out / f'{split}_features.npy', mode='w+', dtype='float64', shape=(len(windows), 2))
        for start in range(0, len(windows), 4096):
            raw[start:start + 4096] = history_features(windows[start:start + 4096], cfg['mab_width'], cfg['gamma'])
        if split == 'train':
            features = transformed(raw)
            scaler = StandardScaler(copy=False)
            features = scaler.fit_transform(features)
            kmeans = KMeans(n_clusters=cfg['k'], n_init=cfg['n_init'], max_iter=cfg['max_iter'],
                            tol=cfg['tolerance'], init='k-means++', algorithm='lloyd',
                            random_state=ctx.seeds['clustering'])
            with threadpool_limits(limits=ctx.config['predictors']['threads']):
                kmeans.fit(features)
            centers = kmeans.cluster_centers_
            order = np.lexsort((centers[:, 1], centers[:, 0]))
            write_json(folder / 'clusterer.json', {
                'mab_width': cfg['mab_width'], 'gamma': cfg['gamma'], 'mean': scaler.mean_.tolist(),
                'scale': scaler.scale_.tolist(), 'centers': centers[order].tolist(),
                'iterations': int(kmeans.n_iter_), 'training_inertia': float(kmeans.inertia_),
            })
            clusterer = load_clusterer(ctx.model)
        labels = np.lib.format.open_memmap(out / f'{split}_labels.npy', mode='w+', dtype='int32', shape=(len(windows),))
        for start in range(0, len(windows), 4096):
            labels[start:start + 4096] = assign_features(clusterer, raw[start:start + 4096])
        counts[split] = np.bincount(labels, minlength=cfg['k']).tolist()
        if split == 'train' and min(counts[split]) == 0:
            raise ValueError('A training cluster is empty. Inspect feature variation and the configured cluster count.')
    write_json(out / 'summary.json', {'feature_columns': ['MSD_MAB', 'spike_rate'], 'cluster_counts': counts})


if __name__ == '__main__':
    with stage_context(3) as context:
        fit_clusters(context)
