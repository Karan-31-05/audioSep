# VoiceSplit V2

Separate two speakers from one 16 kHz mono recording. This is an untrained project. The default network has a single 128-filter encoder convolution and 116,016 trainable parameters. Its bidirectional GRU uses future frames, so the model runs offline.

## Quick start on your GPU machine

Bring the project and the dataset folder together. You can also keep one permanent dataset folder on a shared volume and point the programs to it with `--data PATH`. No Windows paths are built into the training code. Use a fresh Python 3.12 environment and install the PyTorch build recommended for your GPU and driver from [PyTorch](https://pytorch.org/get-started/locally/). Then run these commands in the project folder.

```sh
python -m pip install -r requirements.txt
python check_setup.py --profile pilot --device cuda
python train.py --profile pilot --plan
```

The setup check reads a real mixture, runs an untrained model and checks the shapes, masks and reconstructed sum. The plan lists a destination and parameter count. Neither command fits a model. A CPU is sufficient for the checks with `--device cpu`.

## Choose the dataset and begin training later

**Pilot.** The included dev-clean audio is split into 28 training readers, 6 validation readers and 6 test readers. A pilot run helps debug the pipeline. Keep these scores separate from official-split results.

```sh
python train.py --profile pilot --device cuda
```

**Full experiment.** Use train-clean-100 for training, dev-clean for validation and test-clean for evaluation. If any database is missing, prepare it once with the first command. It skips existing databases. The two additional downloads total about 6.73 GB and need about twice that space during import. Interrupted transfers can resume. When possible, prepare these on the machine that will keep them.

```sh
python prepare_data.py --download
python check_setup.py --profile full --device cuda
python train.py --profile full --device cuda
```

Existing archives or extracted split folders can be imported instead with `python prepare_data.py --source PATH`. See dataset/README.md.

## Architecture study

1. Sweep the encoder width with a single convolutional layer. The settings are 64, 128, 192, 256 and 512 filters.
2. Compare validation SI-SDR improvement, parameter counts, training time and memory use. Prefer a smaller model if differences are negligible.
3. Sweep one through four encoder convolutions at the selected width. Replace 128 below with the width you selected. Further layers use three-frame kernels, stride 1 and padding 1. Their activations are ReLUs.
4. Repeat representative runs with other seeds, for example 2027 and 2028. Keep the test split untouched until model selection is complete.

```sh
python train.py --profile full --sweep filters --plan
python train.py --profile full --sweep filters --device cuda
python train.py --profile full --sweep depth --filters 128 --device cuda
```

For a lighter pilot replace `full` with `pilot`. The sweeps train sequentially. Change the JSON lists under configs to reduce the number of runs. Each run defaults to 3,000 optimizer steps, four five-second mixtures per step and one validation checkpoint every 150 steps. These are initial experiment settings. They do not guarantee convergence. Use `--steps`, `--batch`, `--every`, `--seconds 2` or `--max-gap 10` to change them. The same seeds give paired crops across architectures. The validation history records elapsed time, parameter count and peak CUDA memory allocated by PyTorch.

## Checkpoints

Runs go under runs/PROFILE/STUDY/CONFIGURATION/. Use `--out PATH` for a persistent output directory. Each configuration has its own settings.json, history.json, best.pt and last.pt after validation. best.pt uses mean validation improvement across the four gaps. last.pt includes the optimizer and learning rate scheduler. Repeat the same command with `--resume` to continue after the last checkpoint. Work since the last checkpoint is repeated. For a changed training budget choose a new output folder.

## Evaluate and listen

After training a default full model, run the following from the project root. Use a fresh result folder each time. For the pilot or a sweep, substitute the checkpoint printed by the plan.

```sh
python evaluate.py runs/full/single/f128_d1_5s_gap5_seed2026/best.pt --split valid --device cuda --out runs/validation_report
python separate.py runs/full/single/f128_d1_5s_gap5_seed2026/best.pt mixture.wav --out runs/prediction
```

Evaluation uses the same excerpts at 0, 3, 6 and 9 dB gaps, alternating which speaker is quieter. It reports both-speaker means, quieter-speaker scores where defined and the count of improved pairs. Use `--split test` only for the final comparison. The score is the extra SI-SDR in dB over the unprocessed mixture with a single best speaker ordering per recording. Scores below zero indicate degradation.

For separation use a mono 16 kHz recording between 0.25 seconds and the training duration. The two outputs have arbitrary speaker order. The clean-mixture correction forces their sum to match the input before export. Background noise would also be distributed between the outputs.

## Files and tests

- voicesplit/model.py contains the convolutional encoder, GRU, mask head and transposed convolution decoder.
- voicesplit/data.py selects random crops and makes weighted pairs on demand. The model receives only the sum.
- voicesplit/metrics.py handles speaker-order matching and waveform loss.
- tests/test_project.py checks data isolation, reproducibility, gains, shapes, gradients and scores. Run `python -m unittest discover -s tests -v`. No optimizer steps are performed.
- Git ignores audio databases, archives and runs, while retaining the pilot speaker list. Back up trained checkpoints on persistent storage.

The design draws on [TasNet](https://arxiv.org/abs/1711.00541). This implementation uses a compact bidirectional GRU and direct waveform training.
