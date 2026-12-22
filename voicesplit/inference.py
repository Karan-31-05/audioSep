from pathlib import Path
import torch
from .model import WaveSeparator


def load_run(checkpoint, device='cpu'):
    saved = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
    model = WaveSeparator(**saved['config'])
    model.load_state_dict(saved['model'])
    return model.to(device).eval(), saved['settings']
