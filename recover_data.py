"""Recover VoiceSplit V2 LibriSpeech archives and import them with prepare_data.py.

In the repository: python recover_data.py
On a separate PC: python recover_data.py --archives-only
Copy the three verified .tar.gz files to the GPU PC's dataset/archives folder,
then run python prepare_data.py in the repository. Do not unpack the archives.
"""
import argparse
import hashlib
import http.client
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

# Official OpenSLR 12 mirrors and published data-integrity checksums.
# https://www.openslr.org/12/     https://www.openslr.org/resources/12/md5sum.txt
HOSTS = ("openslr.trmal.net", "openslr.elda.org", "openslr.magicdatatech.com",
         "www.openslr.org")
FILES = {
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
    "train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
}
BLOCK = 1024 * 1024


def verified(path, expected):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def transfer(url, partial, allow_full):
    """Resume exactly at the previous length. Never truncate a partial file."""
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "VoiceSplitV2/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    print(f"Trying {url} at {offset/1e6:.1f} MB", flush=True)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=45) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("Mirror redirected away from HTTPS")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Unexpected content encoding")
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                 response.headers.get("Content-Range", ""))
            if not match:
                raise ValueError("Missing or invalid byte range")
            begin, last, total = map(int, match.groups())
            if begin != offset or not begin <= last < total:
                raise ValueError("Wrong restart position")
        elif response.status == 200:
            total = int(response.headers.get("Content-Length", "0"))
            if offset:
                if not allow_full:
                    raise ValueError("Server ignored the resume request")
                # Last resort for a server without range support. Compare its
                # prefix with the saved bytes before appending anything.
                print("Checking the saved prefix against a full response...", flush=True)
                with partial.open("rb") as old:
                    for block in iter(lambda: old.read(BLOCK), b""):
                        if response.read(len(block)) != block:
                            raise ValueError("Saved prefix and mirror disagree")
        else:
            raise ValueError(f"Unexpected HTTP status {response.status}")
        current = offset
        progress = current + 50*BLOCK
        with partial.open("ab") as stream:
            if current == 0:
                magic = response.read(2)
                if magic != b"\x1f\x8b":
                    raise ValueError("Expected gzip data, received another file or a login page")
                stream.write(magic)
                current = 2
            while True:
                block = response.read(BLOCK)
                if not block:
                    break
                if total and current + len(block) > total:
                    raise ValueError("Response larger than advertised")
                stream.write(block)
                current += len(block)
                if current >= progress:
                    print(f"Saved {current/1e6:.0f} MB", flush=True)
                    progress = current + 50*BLOCK
        if total and current != total:
            raise ConnectionError(f"Stopped at {current} of {total} bytes")


def fetch(folder, split):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (split + ".tar.gz")
    partial = folder / (archive.name + ".part")
    expected = FILES[split]
    if archive.is_file():
        if not verified(archive, expected):
            raise SystemExit(f"Checksum mismatch for {archive}. Move it aside and rerun.")
        print("Verified existing archive", archive)
        return archive
    if partial.exists() and verified(partial, expected):
        partial.rename(archive)
        return archive
    for round_no in range(3):
        for host in HOSTS:
            try:
                transfer(f"https://{host}/resources/12/{archive.name}", partial, round_no > 0)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if isinstance(exc, OSError) and exc.errno in (13, 28, 30):
                    raise
                print("Transfer interrupted:", exc, flush=True)
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                    if partial.exists() and verified(partial, expected):
                        partial.rename(archive)
                        return archive
                continue
            if verified(partial, expected):
                partial.rename(archive)
                print("Verified", archive, flush=True)
                return archive
            print("Checksum did not match. Trying another mirror with the saved bytes.")
        if round_no < 2:
            time.sleep(2**(round_no+1))
    raise SystemExit(f"Could not verify {archive.name}. Existing bytes were kept. "
                     "Retry on another network, or copy a complete archive into "
                     f"{folder} and rerun. Do not create an empty SQLite file.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-only", action="store_true",
                        help="Only download verified archives. No third-party packages needed.")
    parser.add_argument("--splits", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument("--data", type=Path, help="Dataset directory, defaults to dataset/")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root/"prepare_data.py").is_file() and (Path.cwd()/"prepare_data.py").is_file():
        root = Path.cwd()
    importer = root/"prepare_data.py"
    if not args.archives_only and not importer.is_file():
        parser.error("Put recover_data.py beside VoiceSplit V2's prepare_data.py or use --archives-only.")
    data = (args.data or root/"dataset").resolve()
    for split in args.splits:
        db = data/(split+".sqlite3")
        if not args.archives_only and db.is_file():
            if db.stat().st_size == 0:
                raise SystemExit(f"{db} is empty. Move it aside before retrying.")
            print("Keeping existing database", db, flush=True)
            continue
        fetch(data/"archives", split)
        if not args.archives_only:
            subprocess.run([sys.executable, str(importer), "--data", str(data),
                            "--splits", split], check=True)
            if not db.is_file() or db.stat().st_size == 0:
                raise SystemExit(f"Import failed for {db}")
    print("Verified archives in" if args.archives_only else "Prepared data in",
          data/"archives" if args.archives_only else data)


if __name__ == "__main__":
    main()
