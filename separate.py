"""Separate one recording with a trained model. No reference tracks required."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from voicesplit.inference import load_run
from voicesplit.data import RATE


@torch.inference_mode()
def separate(checkpoint, mixture, output, device):
    model, settings = load_run(checkpoint, device)
    info = sf.info(mixture)
    if info.samplerate != RATE or info.channels != 1 or not RATE//4<=info.frames<=RATE*settings['seconds']:
        raise ValueError(f"Use a 16 kHz mono file from 0.25 to {settings['seconds']} seconds.")
    audio,_ = sf.read(mixture,dtype='float32')
    if not np.isfinite(audio).all() or np.max(np.abs(audio))<1e-7:
        raise ValueError('Expected a non-silent finite recording')
    voices=model(torch.from_numpy(audio)[None].to(device))[0].cpu().numpy()
    gain=0.98/max(0.98, float(np.abs(voices).max()))
    output.mkdir(parents=True,exist_ok=False)
    for i,track in enumerate(voices,1):
        sf.write(output/f'voice_{i}.wav',gain*track, RATE, subtype='PCM_16')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('mixture',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    torch.set_num_threads(3)
    separate(args.checkpoint,args.mixture,args.out,args.device)
