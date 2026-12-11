import torch
from torch import nn
from torch.nn import functional as F


class StackedLSTM(nn.Module):
    def __init__(self, horizon, hidden, layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList(nn.LSTM(1 if i == 0 else hidden, hidden, batch_first=True) for i in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        sequence = x.unsqueeze(-1)
        for i, layer in enumerate(self.layers):
            sequence, (hidden, _) = layer(sequence)
            if i + 1 < len(self.layers):
                sequence = self.dropout(sequence)
        return self.head(hidden[-1])


class DLinear(nn.Module):
    def __init__(self, history, horizon, kernel):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError('DLinear requires an odd positive decomposition kernel.')
        self.kernel = kernel
        self.trend = nn.Linear(history, horizon)
        self.residual = nn.Linear(history, horizon)

    def forward(self, x):
        pad = self.kernel // 2
        trend = F.avg_pool1d(F.pad(x.unsqueeze(1), (pad, pad), mode='replicate'), self.kernel, stride=1).squeeze(1)
        return self.trend(trend) + self.residual(x - trend)


class PatchTST(nn.Module):
    def __init__(self, history, horizon, cfg):
        super().__init__()
        self.patch = cfg['patch_len']
        self.stride = cfg['stride']
        if not (0 < self.patch <= history and self.stride > 0):
            raise ValueError('Invalid PatchTST patch length or stride for the configured history.')
        n_patches = 1 + (history + self.stride - self.patch) // self.stride
        dim = cfg['d_model']
        self.weight = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))
        self.embed = nn.Linear(self.patch, dim)
        self.position = nn.Parameter(torch.empty(1, n_patches, dim))
        nn.init.uniform_(self.position, -0.02, 0.02)
        self.dropout = nn.Dropout(cfg['dropout'])
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            dim, cfg['heads'], dim_feedforward=2 * dim, dropout=cfg['dropout'], activation='gelu', batch_first=True
        ) for _ in range(cfg['layers']))
        self.head = nn.Linear(dim * n_patches, horizon)

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True).detach()
        std = (x.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        norm = (x - mean) / std * self.weight + self.bias
        padded = torch.cat((norm, norm[:, -1:].expand(-1, self.stride)), dim=1)
        tokens = self.dropout(self.embed(padded.unfold(-1, self.patch, self.stride)) + self.position)
        for layer in self.layers:
            tokens = layer(tokens)
        pred = self.head(tokens.transpose(1, 2).flatten(1))
        return (pred - self.bias) / (self.weight + 1e-10) * std + mean


def make_network(family, history, horizon, cfg):
    if family == 'mlp':
        sizes = [history, *cfg.get('hidden_sizes', [300, 200]), horizon]
        layers = []
        for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(n_in, n_out))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)
    if family == 'lstm':
        return StackedLSTM(horizon, cfg['hidden_size'], cfg['num_layers'], cfg['dropout'])
    if family == 'dlinear':
        return DLinear(history, horizon, cfg['kernel'])
    if family == 'patchtst':
        return PatchTST(history, horizon, cfg)
    raise ValueError(f'Unknown neural predictor {family!r}.')
