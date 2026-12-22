"""Learnable audio analysis, optional extra CNN layers and a BiGRU separator."""
import torch
from torch import nn
import torch.nn.functional as F


class WaveSeparator(nn.Module):
    """[batch, samples] -> [batch, 2, samples] at 16 kHz. Offline, non-causal."""
    def __init__(self, filters=128, depth=1):
        super().__init__()
        if filters < 1 or depth < 1:
            raise ValueError("Choose positive filters and depth")
        self.filters = filters
        self.depth = depth
        self.encoder = nn.Conv1d(1, filters, 128, stride=64, bias=False)
        blocks = []
        for _ in range(depth - 1):
            blocks += [nn.Conv1d(filters, filters, 3, padding=1, bias=False), nn.ReLU()]
        self.extra_layers = nn.Sequential(*blocks)
        self.features = nn.Sequential(nn.LayerNorm(filters), nn.Linear(filters, 48))
        self.context = nn.GRU(48, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, 2 * filters)
        self.decoder = nn.ConvTranspose1d(filters, 1, 128, stride=64, bias=False)

    def forward(self, x, return_masks=False):
        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError("Expected non-empty mono waveforms with shape [batch, samples]")
        batch, length = x.shape
        padded = F.pad(x[:, None], (64, 64 + (-length) % 64))
        features = self.extra_layers(F.relu(self.encoder(padded)))
        frames = self.features(features.transpose(1, 2))
        context, _ = self.context(frames)
        scores = self.head(context).reshape(batch, -1, 2, self.filters)
        masks = scores.softmax(dim=2).permute(0, 2, 3, 1)
        separated = features[:, None] * masks
        waves = self.decoder(separated.flatten(0, 1))
        waves = waves.reshape(batch, 2, -1)[:, :, 64:64+length]
        # Valid for these clean two-voice mixtures. No separate background track.
        waves = waves + (x[:, None] - waves.sum(1, keepdim=True)) * 0.5
        return (waves, masks) if return_masks else waves

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
