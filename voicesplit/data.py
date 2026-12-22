"""Read compressed LibriSpeech from SQLite. Each worker opens its own read-only handle."""
from pathlib import Path
import hashlib
import io
import json
import os
import random
import sqlite3

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset'
RATE = 16000
SPLITS = {'train': 'train-clean-100', 'valid': 'dev-clean', 'test': 'test-clean'}


def connect(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)


def load_catalog(data, profile):
    """Validate isolation before constructing any training samples."""
    if profile not in ('pilot','full'):
        raise ValueError('Unknown profile')
    data = Path(data)
    catalog = {}
    pilot = (json.loads((data/'manifests'/'pilot.json').read_text(encoding='utf8'))
             if profile == 'pilot' else None)
    loaded, used = {}, set()
    for phase, subset in SPLITS.items():
        subset = 'dev-clean' if pilot is not None else subset
        path = data/(subset+'.sqlite3')
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing. Run python prepare_data.py --download')
        if subset not in loaded:
            db = connect(path)
            try:
                check = db.execute('SELECT split,rate,count FROM info').fetchone()
                by_speaker = {}
                rows = db.execute('SELECT id,speaker,frames FROM clips ORDER BY id')
                for clip, speaker, frames in rows:
                    if speaker != clip.split('-')[0] or frames <= 0:
                        raise ValueError(f'Unexpected recording ID {clip}')
                    by_speaker.setdefault(speaker, []).append((clip, frames))
                if check != (subset, RATE, sum(map(len, by_speaker.values()))):
                    raise ValueError(f'Unexpected database metadata: {path}')
                loaded[subset] = by_speaker
            finally:
                db.close()
        all_ids = loaded[subset]
        ids = sorted(pilot[phase]) if pilot is not None else sorted(all_ids)
        if len(ids)<2 or len(set(ids)) != len(ids) or used.intersection(ids):
            raise ValueError('Need distinct, non-overlapping speaker groups')
        used.update(ids)
        catalog[phase] = (path, {s: all_ids[s] for s in ids})
    return catalog


def catalog_signature(catalog):
    items = {phase: (p.name, speakers) for phase, (p,speakers) in catalog.items()}
    return hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()


def mix(a,b,db):
    """db is the target RMS level of A relative to B. Keep the exact scaled sources."""
    x = np.stack([a,b]).astype(np.float32)
    level = np.sqrt(np.mean(np.square(x.astype(np.float64)),axis=1))
    if not np.isfinite(level).all() or level.min() < 1e-6:
        raise ValueError('Silent or invalid excerpt')
    x *= (np.array([10**(db/20),1.0])/level)[:,None]
    x *= 0.95 / max(np.abs(x).max(), np.abs(x.sum(0)).max())
    return torch.from_numpy(x)


class Mixtures(Dataset):
    """An index is a repeatable recipe. No generated mixture files are needed."""
    def __init__(self,catalog,phase,count,seconds=5,seed=2026,gap=5,offset=0):
        self.path, speakers = catalog[phase]
        self.length = int(seconds*RATE)
        if count <= 0 or self.length<128 or not 0<=gap<=30:
            raise ValueError('Invalid count, duration or level gap')
        self.clips = {s: [(c,n) for c,n in items if n>=self.length]
                      for s,items in speakers.items()}
        self.ids = sorted(s for s,v in self.clips.items() if v)
        if len(self.ids)<2:
            raise ValueError('Need two speakers with clips of the requested duration')
        self.phase, self.count, self.seed = phase, count, seed
        self.gap, self.offset = gap, offset
        self.db = self.pid = None

    def __len__(self):
        return self.count

    def __getstate__(self):
        return dict(self.__dict__, db=None, pid=None)

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = self.pid = None

    def read(self, clip, start):
        if self.pid != os.getpid():
            self.close()
            self.db, self.pid = connect(self.path), os.getpid()
        raw = self.db.execute('SELECT flac FROM clips WHERE id=?',(clip,)).fetchone()[0]
        x, rate = sf.read(io.BytesIO(raw), start=start, frames=self.length, dtype='float32')
        if rate != RATE or x.shape != (self.length,):
            raise ValueError(f'Bad audio in {clip}')
        return x

    def __getitem__(self,i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        case = self.offset+i
        rng = random.Random(f'{self.seed}:{self.phase}:{case}')
        # Same recording IDs and offsets across architectures and validation gaps.
        for attempt in range(12):
            samples, names, starts = [], [], []
            for speaker in rng.sample(self.ids,2):
                clip, n = rng.choice(self.clips[speaker])
                start = rng.randint(0,n-self.length)
                samples.append(self.read(clip,start))
                names.append(clip)
                starts.append(start)
            if all(float(np.mean(x*x))>1e-10 for x in samples):
                break
        else:
            raise ValueError('Too many silent excerpts')
        db = (rng.uniform(-self.gap,self.gap) if self.phase=='train'
              else self.gap * (1 if case%2 else -1))
        return {'refs':mix(*samples, db), 'db':db, 'case':case,
                'clip_a':names[0], 'clip_b':names[1],
                'start_a':starts[0], 'start_b':starts[1]}
