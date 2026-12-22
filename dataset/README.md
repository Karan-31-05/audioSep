# Local training data

The SQLite databases contain **actual FLAC audio bytes**, speaker IDs and sample counts. No external drive or database server is needed after preparation. Each process opens a read-only handle and fetches individual recordings for its current batch. Keeping one database per split makes the dataset easier to move between machines.

| File | Use |
| --- | --- |
| dev-clean.sqlite3 | Local pilot data and full-profile validation |
| train-clean-100.sqlite3 | Full-profile training |
| test-clean.sqlite3 | Final evaluation for the full profile |
| manifests/*.csv | Recording IDs, reader IDs and sample counts for prepared splits |
| manifests/*.json | Counts and duration for each prepared split |
| manifests/pilot.json | Disjoint pilot reader assignments |

The pilot split contains 2,703 files from 40 speakers. At five seconds, 1,585 recordings are long enough. A crop is selected without extending short recordings. The training loader chooses two different speakers every time, normalizes their levels, applies a random gain difference and scales the sum to avoid clipping. Mixtures exist only for the current batch. The source audio is never edited.

If the larger splits are missing, run `python prepare_data.py --download` once in the project root. It keeps the raw archives in dataset/archives and imports the compressed audio directly. The checksums come from [OpenSLR](https://www.openslr.org/resources/12/md5sum.txt). An existing source tree can be imported with `python prepare_data.py --source PATH --splits dev-clean` when PATH contains the dev-clean directory. Include the entire dataset folder when transferring the project, or pass its location with --data.

**Source and licensing.** LibriSpeech ASR corpus, © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See LICENSE.txt and [OpenSLR 12](https://www.openslr.org/12/). The database retains the original FLAC bytes. Cropping, gain adjustments and mixing happen during loading.
