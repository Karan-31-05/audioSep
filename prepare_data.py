"""Import original 16 kHz LibriSpeech FLAC files. No training and no bulk extraction."""
from pathlib import Path
from contextlib import closing
import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
import tarfile
import urllib.request

import soundfile as sf

ROOT = Path(__file__).resolve().parent
# Published file checksums and expected count of utterances.
SOURCE = {
    'train-clean-100': ('2a93770f6d5c6c964bc36631d331a522', 28539),
    'dev-clean': ('42e2234ba48799c1f50f24a7926300a1', 2703),
    'test-clean': ('32fa31d27d2e1cad72775fee3f4849a9', 2620),
}


def fingerprint(path):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(split, folder):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (split + '.tar.gz')
    if archive.exists():
        return archive
    partial = archive.with_suffix('.gz.part')
    offset = partial.stat().st_size if partial.exists() else 0
    url = 'https://www.openslr.org/resources/12/' + archive.name
    request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
    print('Downloading', url, 'starting at byte', offset, flush=True)
    with urllib.request.urlopen(request, timeout=120) as r:
        if r.status == 206 and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
            raise ValueError('Unexpected resume position')
        with partial.open('ab' if r.status == 206 else 'wb') as out:
            for i, buf in enumerate(iter(lambda: r.read(2**20), b'')):
                out.write(buf)
                if i % 50 == 0:
                    print(f'{out.tell()/1e6:.1f} MB saved', flush=True)
    if fingerprint(partial) != SOURCE[split][0]:
        raise ValueError(f'Incomplete or incorrect archive at {partial}. Check the download.')
    partial.rename(archive)
    return archive


def recordings(source, split):
    if source.is_dir():
        for file in sorted(source.rglob('*.flac')):
            yield file.stem, file.read_bytes()
    else:
        if fingerprint(source) != SOURCE[split][0]:
            raise ValueError(f'Checksum mismatch for {source}')
        with tarfile.open(source, 'r|gz', bufsize=1024*1024) as archive:
            for member in archive:
                if member.isfile() and member.name.startswith('LibriSpeech/' + split + '/') and member.name.endswith('.flac'):
                    with archive.extractfile(member) as f:
                        yield Path(member.name).stem, f.read()


def build(data, split, source):
    db = data / (split + '.sqlite3')
    data.mkdir(parents=True, exist_ok=True)
    index = data / 'manifests'
    index.mkdir(exist_ok=True)
    if db.exists():
        print('Keeping existing database', db)
        return
    tmp = data / (split + f'.building-{os.getpid()}')
    if tmp.exists():
        raise FileExistsError(tmp)
    rows, speakers, total_frames = [], set(), 0
    try:
        with closing(sqlite3.connect(tmp)) as conn:
            conn.execute('CREATE TABLE clips (id TEXT PRIMARY KEY, speaker TEXT, frames INTEGER, flac BLOB)')
            conn.execute('CREATE TABLE info (split TEXT, rate INTEGER, count INTEGER)')
            for clip, audio in recordings(source, split):
                fields = clip.split('-')
                if len(fields) != 3 or not all(x.isdigit() for x in fields):
                    raise ValueError(clip)
                meta = sf.info(io.BytesIO(audio))
                if meta.channels != 1 or meta.samplerate != 16000 or meta.frames < 1 or meta.format != 'FLAC':
                    raise ValueError(f'Expected nonempty mono 16 kHz FLAC, got {clip}')
                speaker = fields[0]
                row = (clip, speaker, meta.frames)
                conn.execute('INSERT INTO clips VALUES (?,?,?,?)', (*row, audio))
                rows.append(row)
                speakers.add(speaker)
                total_frames += meta.frames
                if len(rows) % 2000 == 0:
                    conn.commit()
                    print(split, len(rows), 'recordings', flush=True)
            if len(rows) != SOURCE[split][1]:
                raise ValueError(f'Expected {SOURCE[split][1]} recordings in {split}, found {len(rows)}')
            conn.execute('INSERT INTO info VALUES (?,?,?)', (split, 16000, len(rows)))
            conn.commit()
        report = {'split':split,'clips':len(rows),'speakers':len(speakers),
                  'hours':round(total_frames/16000/3600,3),'rate_hz':16000,
                  'five_second_clips':sum(n>=80000 for _,_,n in rows)}
        with (index/(split + '.csv')).open('w', newline='',encoding='utf8') as f:
            writer = csv.writer(f)
            writer.writerow(['clip_id','speaker','frames'])
            writer.writerows(sorted(rows))
        (index/(split+'.json')).write_text(json.dumps(report, indent=2), encoding='utf8')
        if db.exists():
            raise FileExistsError(db)
        tmp.rename(db)
        print(json.dumps(report), flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'dataset')
    p.add_argument('--source', type=Path, help='Parent of split folders or tar.gz archives')
    p.add_argument('--download', action='store_true', help='Fetch missing splits from OpenSLR')
    p.add_argument('--splits', nargs='+', choices=SOURCE, default=list(SOURCE))
    a=p.parse_args()
    source = a.source or a.data/'archives'
    for split in a.splits:
        if (a.data/(split+'.sqlite3')).exists():
            print('Already prepared', split)
            continue
        candidates = [source/split, source/'LibriSpeech'/split, source/(split+'.tar.gz')]
        existing = next((x for x in candidates if x.exists()),None)
        if not existing:
            if not a.download:
                raise SystemExit(f'{split} missing under {source}. Use --download or --source PATH')
            existing = download(split, source)
        build(a.data, split, existing)


if __name__ == '__main__':
    main()
