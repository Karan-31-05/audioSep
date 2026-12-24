"""VoiceSplit TCN. Put beside train.py. Default: start or resume full CUDA training.

Use --separate path.wav --checkpoint path.pt --out new_folder for CPU prediction.
Use --evaluate valid or --evaluate test with --checkpoint for the full data report.
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from voicesplit.data import DATA, RATE, ROOT, Mixtures, load_catalog, catalog_signature
from voicesplit.metrics import improvement, pit_loss


class Block(nn.Module):
    """Noncausal residual temporal block with a depthwise dilated convolution."""
    def __init__(self, width, hidden, dilation, final):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(width, hidden, 1, bias=False),
            nn.PReLU(hidden), nn.GroupNorm(1, hidden),
            nn.Conv1d(hidden, hidden, 3, dilation=dilation, padding=dilation,
                      groups=hidden, bias=False),
            nn.PReLU(hidden), nn.GroupNorm(1, hidden))
        self.residual = None if final else nn.Conv1d(hidden, width, 1)
        self.skip = nn.Conv1d(hidden, width, 1)

    def forward(self, x):
        h = self.body(x)
        return (x if self.residual is None else x + self.residual(h)), self.skip(h)


class TCNSeparator(nn.Module):
    def __init__(self, filters=256, width=128, hidden=256, stacks=3, levels=8):
        super().__init__()
        self.encoder = nn.Conv1d(1, filters, 64, stride=32, bias=False)
        self.input = nn.Sequential(nn.GroupNorm(1, filters), nn.Conv1d(filters, width, 1))
        self.blocks = nn.ModuleList(
            Block(width, hidden, 2 ** (i % levels), i == stacks * levels - 1)
            for i in range(stacks * levels))
        self.output = nn.Sequential(nn.PReLU(width), nn.Conv1d(width, 2 * filters, 1))
        self.decoder = nn.ConvTranspose1d(filters, 1, 64, stride=32, bias=False)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, return_masks=False):
        if x.ndim != 2 or x.shape[-1] == 0:
            raise ValueError("Expected mono audio [batch, samples]")
        b, n = x.shape
        scale = x.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        padded = F.pad((x / scale)[:, None], (32, 32 + (-n) % 32))
        enc = F.relu(self.encoder(padded))
        z = self.input(enc)
        skips = 0
        for block in self.blocks:
            z, skip = block(z)
            skips = skips + skip
        logits = self.output(skips / math.sqrt(len(self.blocks)))
        masks = logits.reshape(b, 2, enc.shape[1], -1).softmax(1)
        features = (masks * enc[:, None]).flatten(0, 1)
        raw = self.decoder(features).reshape(b, 2, -1)[:, :, 32:32+n] * scale[:, None]
        # Project estimates onto the clean two-source mixture constraint.
        result = raw + (x[:, None] - raw.sum(1, keepdim=True)) * 0.5
        return (result, masks) if return_masks else result


ARCH = dict(filters=256, width=128, hidden=256, stacks=3, levels=8)
RUN = ROOT / 'runs' / 'full' / 'tcn' / 'f256_s3_l8_5s_seed2026'
GAPS = (0, 3, 6, 9)


def atomic(path, value):
    tmp = path.with_name(path.name + '.part')
    if path.suffix == '.pt':
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    os.replace(tmp, path)


def restore(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('architecture') != 'voicesplit_tcn_v1':
        raise ValueError('Expected a VoiceSplit TCN checkpoint')
    net = TCNSeparator(**saved['config'])
    net.load_state_dict(saved['model'])
    return net.to(device).eval(), saved['settings']


def write_tracks(folder, voices):
    if not torch.isfinite(voices).all():
        raise ValueError('Nonfinite prediction')
    gain = 0.98 / max(0.98, float(voices.abs().max()))
    for i, x in enumerate(voices, 1):
        sf.write(folder / f'voice_{i}.wav', (gain*x).cpu().numpy(), RATE, subtype='PCM_16')


@torch.inference_mode()
def separate(checkpoint, source, output, device='cpu'):
    net, cfg = restore(checkpoint, device)
    info = sf.info(source)
    if info.samplerate != RATE or info.channels != 1 or not RATE//4 <= info.frames <= RATE*cfg['seconds']:
        raise ValueError('Use 16 kHz mono audio between 0.25 and 5 seconds')
    x = torch.from_numpy(sf.read(source, dtype='float32')[0])
    if not torch.isfinite(x).all() or x.abs().max() < 1e-7:
        raise ValueError('Silent or invalid audio')
    y = net(x[None].to(device))[0]
    output.mkdir(parents=True, exist_ok=False)
    write_tracks(output, y)
    print('Separated audio saved in', output)


def validation_data(catalog, cfg):
    batches = []
    for gap in GAPS:
        ds = Mixtures(catalog, 'valid', cfg['valid_cases'], cfg['seconds'], cfg['seed'], gap)
        try:
            batches.extend((gap, b['refs']) for b in DataLoader(ds, batch_size=cfg['batch']))
        finally:
            ds.close()
    return batches


@torch.inference_mode()
def validate(net, batches, device):
    net.eval()
    groups = {gap: [] for gap in GAPS}
    for gap, refs in batches:
        refs = refs.to(device)
        groups[gap].append(improvement(net(refs.sum(1)), refs).cpu())
    return {str(gap): torch.cat(values).mean().item() for gap, values in groups.items()}


@torch.inference_mode()
def preview(net, catalog, cfg, out, device, step):
    # Same pair as VoiceSplitCheck --demo. Never used to select the checkpoint.
    ds = Mixtures(catalog, 'valid', 1, cfg['seconds'], cfg['seed'], 0, offset=cfg['valid_cases'])
    try:
        refs = ds[0]['refs']
    finally:
        ds.close()
    mix = refs.sum(0)
    estimate = net.eval()(mix[None].to(device))[0]
    folder = out / 'preview'
    folder.mkdir(exist_ok=True)
    sf.write(folder / 'mixture.wav', mix.numpy(), RATE, subtype='FLOAT')
    for k, ref in zip('ab', refs):
        sf.write(folder / f'reference_{k}.wav', ref.numpy(), RATE)
    write_tracks(folder, estimate)
    atomic(folder / 'step.json', {'step': step})


def train(data, out, device, *, steps=50000, batch=4, every=500, valid_cases=32,
          profile='full', stop_after=None):
    # The pilot profile and bounded stop are for regression tests only.
    if min(steps, batch, every, valid_cases) <= 0:
        raise ValueError('Invalid training configuration')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Select the department audioSep virtual environment.')
    torch.manual_seed(2026)
    catalog = load_catalog(data, profile)
    cfg = dict(architecture='voicesplit_tcn_v1', profile=profile, config=ARCH, seed=2026,
               batch=batch, steps=steps, seconds=5, max_gap=5, every=every, lr=0.001,
               valid_cases=valid_cases, catalog=catalog_signature(catalog))
    out.mkdir(exist_ok=True, parents=True)
    # Hold an OS lock during the run. Windows releases it even after a crash.
    with open(out / 'training.lock', 'a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(cfg, catalog, out, device, stop_after)


def run(cfg, catalog, out, device, stop_after):
    def log(msg):
        line = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}'
        print(line, flush=True)
        with (out / 'train.log').open('a', encoding='utf8') as f:
            print(line, file=f)

    settings = out / 'settings.json'
    last, best_path = out / 'last.pt', out / 'best.pt'
    if settings.exists():
        if json.loads(settings.read_text(encoding='utf8')) != cfg:
            raise ValueError('Settings or dataset changed. Choose another output folder.')
    elif any(p.name != 'training.lock' for p in out.iterdir()):
        raise FileExistsError('Existing folder contains other work. Choose a fresh --out.')
    if best_path.exists() and not last.exists():
        raise FileExistsError('Missing last.pt. Preserve best.pt and use another --out.')
    atomic(settings, cfg)
    model = TCNSeparator(**ARCH).to(device)
    steps, batch = cfg['steps'], cfg['batch']
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-5)
    first, best, history = 0, -math.inf, []
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['settings'] != cfg:
            raise ValueError('Incompatible checkpoint. Use a new output folder.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        first, best, history = state['step'], state['best'], state['history']
        if history and history[-1]['step'] == first and history[-1]['validation_si_sdri_db'] == best:
            if not best_path.exists() or torch.load(best_path, map_location='cpu', weights_only=True)['step'] != first:
                atomic(best_path, {k:v for k,v in state.items() if k not in ('optimizer','history')})
            if first == steps or not (out / 'preview' / 'step.json').exists():
                preview(model, catalog, cfg, out, device, first)
        elif history and not best_path.exists():
            raise FileNotFoundError('Restore the previous best.pt before resuming')
        atomic(out / 'history.json', history)
        del state
    gpu = torch.cuda.get_device_name() if device == 'cuda' else 'CPU'
    log(f'{gpu} | {model.parameter_count:,} parameters | {first}/{steps} | {out}')
    if first == steps:
        log('Already complete')
        return
    batches = validation_data(catalog, cfg)
    ds = Mixtures(catalog, 'train', (steps-first)*batch, cfg['seconds'], cfg['seed'],
                  cfg['max_gap'], offset=first*batch)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    tick = time.monotonic()
    loss_sum, seen = 0.0, 0
    try:
        for step, item in enumerate(loader, first+1):
            model.train()
            warm = min(500, max(1, steps//10))
            phase = max(0, step-warm) / max(1, steps-warm)
            lr = cfg['lr'] * min(1, step/warm) * (0.525 + 0.475*math.cos(math.pi*phase))
            for group in opt.param_groups:
                group['lr'] = lr
            refs = item['refs'].to(device)
            opt.zero_grad(set_to_none=True)
            loss = pit_loss(model(refs.sum(1)), refs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item()
            seen += 1
            check = step % cfg['every'] == 0 or step == steps
            if step in (first+1, 10, 25) or step % 50 == 0 or check:
                elapsed = time.monotonic() - tick
                eta = elapsed / (step-first) * (steps-step) / 3600
                log(f'Step {step}/{steps} | mean loss {loss_sum/seen:.3f} | lr {lr:.6g} | ETA {eta:.2f} h')
            better = False
            if check:
                scores = validate(model, batches, device)
                score = sum(scores.values()) / len(scores)
                if not math.isfinite(score):
                    raise ValueError('Nonfinite validation score')
                better = score > best
                best = max(score, best)
                history.append(dict(step=step, loss=loss_sum/seen, validation_si_sdri_db=score,
                                    gap_scores_db=scores, lr=lr, parameters=model.parameter_count))
                loss_sum, seen = 0.0, 0
                log(f'Validation SI-SDRi {score:+.3f} dB | best {best:+.3f} dB')
            if check or step in (25, 100, stop_after):
                payload = dict(model=model.state_dict(), settings=cfg, config=ARCH,
                               architecture=cfg['architecture'], step=step, best=best)
                atomic(last, dict(payload, optimizer=opt.state_dict(), history=history))
                if check:
                    atomic(out / 'history.json', history)
                if better:
                    atomic(best_path, payload)
                    preview(model, catalog, cfg, out, device, step)
                    log('Updated best.pt and preview audio')
            if step == stop_after:
                return
    finally:
        ds.close()
    log(f'Complete | best validation SI-SDRi {best:+.3f} dB')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--separate', type=Path)
    mode.add_argument('--evaluate', choices=['valid', 'test'])
    p.add_argument('--checkpoint', type=Path, default=RUN / 'best.pt')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path)
    p.add_argument('--count', type=int, default=200)
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.separate:
        separate(args.checkpoint, args.separate, args.out or ROOT / 'runs' / datetime.now().strftime('tcn_audio_%Y%m%d_%H%M%S_%f'))
    elif args.evaluate:
        import evaluate
        evaluate.load_run = restore
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        report = args.out or ROOT / 'runs' / datetime.now().strftime('tcn_scores_%Y%m%d_%H%M%S_%f')
        evaluate.evaluate(args.checkpoint, args.data, args.evaluate, args.count, device, report)
    else:
        train(args.data, args.out or RUN, 'cuda')


if __name__ == '__main__':
    main()
