"""Fine-tune the XLS-R + AASIST detector of Tak et al. (SSL_Anti-spoofing) from a
checkpoint, on a corpus built by scripts/build_protocol.py, with options that cut the
GPU memory so the run fits in a shared slice of an ICE GPU (8 GB per job).

The model, the data loading (genSpoof_list, Dataset_ASVspoof2019_train, RawBoost) and
the loss (cross-entropy weighted [0.1, 0.9]) are Tak's, imported from his repository;
only the training loop is rewritten. With every option off it does what main_SSL_LA.py
does, except that validation runs without gradients (same values, less memory).

Memory options (see the README of the run in --out/run.json):
  --adam-8bit                 Adam state stored on 8 bits (bitsandbytes): about 2.5 GB -> 0.6 GB
  --freeze-feature-extractor  XLS-R's 7 convolutions on the raw waveform are not trained
                              (fairseq's feature_grad_mult = 0, as in wav2vec 2.0 fine-tuning):
                              their activations are no longer kept for backpropagation
  --bf16                      mixed precision: matrix products and activations in bfloat16,
                              weights and updates in float32
  --fp16                      same with float16, for GPUs without bfloat16 (T4); the loss is
                              scaled (GradScaler) so small gradients do not underflow
  --accumulation K            gradients of K batches summed before each update, so the
                              update is that of a batch of K x --batch-size (BatchNorm still
                              sees --batch-size files)

Each epoch: training, validation loss on the dev protocol, checkpoint
--out/epoch_<N>.pth (full state dict, without the DataParallel prefix, loadable by
eval_eer.py), and a line in --out/run.json with the losses, the duration and the peak
GPU memory.

Example (from ~/deepfakesDetection, on ICE: slurm/train_mirror.sh):
    python scripts/train_mirror.py --corpus data/LA_mirror --out runs/mirror \
        --batch-size 4 --num-epochs 5 --algo 3 --adam-8bit --freeze-feature-extractor --bf16

Fixed number of updates, with a second corpus mixed in at a fixed share (étape 7, --updates):
  every update sees --batch-size x --accumulation files: --extra-per-update of them from --extra-list
  (files under --extra-root, written by build_spoofceleb_protocol.py), the others from ASVspoof 2019 LA
  train. Each source is read in shuffled passes, so a small list is repeated and a list of
  --updates x --extra-per-update files is seen once. With --extra-bonafide-share, each extra slot is a
  bona fide file with that probability; a class missing from the extra list is then taken from ASVspoof
  train (so every run keeps the same class mix). The 12 files of an update are shuffled across its batches.
  At each quarter of the updates: checkpoint, then the EER on --selection-list (no RawBoost, same input as
  eval_eer.py); the quarter with the lowest EER on the whole list (earliest on a tie) is kept as
  --out/retenu.pth, the others are deleted unless --keep-quarter-checkpoints. --out/reprise.pth (model,
  optimizer, loss scaler, position) is written every --resume-every updates: running the same command
  again resumes from it (RawBoost draws differ after a resume). run.json then holds the loss curve, the
  selection EERs and the files seen per source and class.

    python scripts/train_mirror.py --la-root /content/etape7_paquet/LA --out runs/C1 --updates 6376 \
        --accumulation 3 --extra-list protocoles/listes/C1.csv --extra-root /content/spoofceleb_audio \
        --extra-per-update 8 --selection-list protocoles/selection.csv --adam-8bit --fp16

Level normalization (étape 13, partie B, --level-dbfs, with --updates only): every training file, bona fide and
spoofed, ASVspoof and extra, is set to that RMS level by degrade_itw.niveau_rms on the decoded 16 kHz audio, before
RawBoost and the pad to 64 600; the files of --selection-list get the same normalization before the crop, as
finetune_eval.py score --level-dbfs, so the quarter is chosen on the input the model will be scored on. The level is
saved in run.json, and a resume with another level is refused.

David's augmentation (étape 14, --noise-bank and/or --rir-bank, with --updates only): the Augmenter of
scripts/augment.py, with the settings of scripts/train_aug.py (reverberation with probability --p-rir, MUSAN noise or
music at an SNR drawn in [--snr-min, --snr-max] with probability --p-noise, MP3 or Opus with probability --p-codec), is
applied to every training file after RawBoost and the pad to 64 600, as in train_aug.py. Like train_aug.py, each bank
is split 80/20 (AudioBank.split, seed 0) and only the 80 % part is used; the names of the other 20 % are written to
--out/bruits_test.txt and --out/rir_test.txt. train_aug.py trains without RawBoost: pass --algo 0 for the same input.
The selection list is never augmented. The settings are saved in run.json, and a resume with other settings is refused.
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROTOCOL_DIRECTORY = "ASVspoof_LA_cm_protocols"
TRAIN_PROTOCOL = "ASVspoof2019.LA.cm.train.trn.txt"
DEV_PROTOCOL = "ASVspoof2019.LA.cm.dev.trl.txt"

# RawBoost parameters, with the defaults of main_SSL_LA.py (Dataset_ASVspoof2019_train reads them from args)
RAWBOOST_DEFAULTS = {
    "nBands": 5, "minF": 20, "maxF": 8000, "minBW": 100, "maxBW": 1000,
    "minCoeff": 10, "maxCoeff": 100, "minG": 0, "maxG": 0,
    "minBiasLinNonLin": 5, "maxBiasLinNonLin": 20, "N_f": 5,
    "P": 10, "g_sd": 2, "SNRmin": 10, "SNRmax": 40,
}


# CPUs this process may use (sched_getaffinity does not exist on macOS).
def available_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


# CUDA on ICE, MPS on an Apple Silicon Mac, CPU otherwise.
def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Peak memory of the device in GiB (CUDA: peak allocated; MPS: memory currently held by the driver).
def peak_memory_gib(device: str) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    return 0.0


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Fine-tune XLS-R + AASIST with low GPU memory.")
    argument_parser.add_argument("--corpus", type=Path,
                                 help="directory written by build_protocol.py (default: the protocols of --la-root)")
    argument_parser.add_argument("--la-root", type=Path, default=Path("data/LA"))
    argument_parser.add_argument("--tak-repo", type=Path, default=Path("external/SSL_Anti-spoofing"))
    argument_parser.add_argument("--init", type=Path, default=Path("poids/Best_LA_model_for_DF.pth"),
                                 help="checkpoint to start from")
    argument_parser.add_argument("--out", type=Path, required=True, help="directory for checkpoints and run.json")
    argument_parser.add_argument("--start-epoch", type=int, default=0,
                                 help="number of the first epoch, when resuming from an epoch_<N>.pth given as --init")
    argument_parser.add_argument("--num-epochs", type=int, default=5)
    argument_parser.add_argument("--batch-size", type=int, default=4)
    argument_parser.add_argument("--accumulation", type=int, default=1)
    argument_parser.add_argument("--lr", type=float, default=1e-6)
    argument_parser.add_argument("--weight-decay", type=float, default=1e-4)
    argument_parser.add_argument("--class-weights", type=float, nargs=2, default=[0.1, 0.9],
                                 help="weights of spoof and bonafide in the cross-entropy, as Tak")
    argument_parser.add_argument("--algo", type=int, default=3, help="RawBoost (main_SSL_DF.py uses 3)")
    argument_parser.add_argument("--seed", type=int, default=1234)
    argument_parser.add_argument("--workers", type=int, default=available_cpu_count())
    argument_parser.add_argument("--device", help="cuda, mps or cpu (default: detected)")
    argument_parser.add_argument("--adam-8bit", action="store_true")
    argument_parser.add_argument("--freeze-feature-extractor", action="store_true")
    argument_parser.add_argument("--bf16", action="store_true")
    argument_parser.add_argument("--fp16", action="store_true",
                                 help="float16 mixed precision with loss scaling, for GPUs without bfloat16 (T4)")
    argument_parser.add_argument("--log-every", type=int, default=100, help="print progress every N updates")
    argument_parser.add_argument("--note", default="", help="why this run was made, saved in run.json")
    # Fixed number of updates with a second corpus (étape 7)
    argument_parser.add_argument("--updates", type=int, help="number of updates (replaces --num-epochs)")
    argument_parser.add_argument("--extra-list", type=Path, help="CSV of build_spoofceleb_protocol.py (racine, chemin, label)")
    argument_parser.add_argument("--extra-root", type=Path, help="root of the paths of --extra-list (racine spoofceleb)")
    argument_parser.add_argument("--extra-per-update", type=int, default=0, help="files of --extra-list in each update")
    argument_parser.add_argument("--extra-bonafide-share", type=float,
                                 help="probability that an extra slot is bona fide (default: the list as it is)")
    argument_parser.add_argument("--selection-list", type=Path, help="CSV of files scored at each quarter")
    argument_parser.add_argument("--quarters", type=int, default=4)
    argument_parser.add_argument("--keep-quarter-checkpoints", action="store_true")
    argument_parser.add_argument("--resume-every", type=int, default=500, help="updates between two reprise.pth")
    argument_parser.add_argument("--selection-batch-size", type=int, default=16)
    argument_parser.add_argument("--level-dbfs", type=float, default=None,
                                 help="RMS level imposed on every training and selection file (étape 13 : -23)")
    # David's augmentation (étape 14), defaults of scripts/train_aug.py
    argument_parser.add_argument("--noise-bank", type=Path, help="musan.npy of pack_audio.py (with its .json)")
    argument_parser.add_argument("--rir-bank", type=Path, help="simulated_rirs.npy of pack_audio.py (with its .json)")
    argument_parser.add_argument("--p-rir", type=float, default=0.3)
    argument_parser.add_argument("--p-noise", type=float, default=0.5)
    argument_parser.add_argument("--p-codec", type=float, default=0.3)
    argument_parser.add_argument("--snr-min", type=float, default=0.0)
    argument_parser.add_argument("--snr-max", type=float, default=20.0)
    arguments = argument_parser.parse_args()
    if arguments.level_dbfs is not None and arguments.updates is None:
        argument_parser.error("--level-dbfs needs --updates")
    if (arguments.noise_bank or arguments.rir_bank) and arguments.updates is None:
        argument_parser.error("--noise-bank and --rir-bank need --updates")
    if arguments.bf16 and arguments.fp16:
        argument_parser.error("choose --bf16 or --fp16, not both")
    if arguments.updates is None and (arguments.extra_list or arguments.extra_per_update):
        argument_parser.error("--extra-list needs --updates")
    if arguments.extra_per_update and not (arguments.extra_list and arguments.extra_root):
        argument_parser.error("--extra-per-update needs --extra-list and --extra-root")
    if arguments.extra_per_update > arguments.batch_size * arguments.accumulation:
        argument_parser.error("--extra-per-update is larger than --batch-size x --accumulation")
    # Names Tak's code reads from args
    for name, value in RAWBOOST_DEFAULTS.items():
        setattr(arguments, name, value)
    arguments.cudnn_deterministic_toggle = True
    arguments.cudnn_benchmark_toggle = False
    return arguments


# Tak's Model loads xlsr2_300m.pt from the current directory, so it is built from inside his repository.
def build_model(arguments: argparse.Namespace, device: str):
    from model import Model
    current_directory = os.getcwd()
    os.chdir(arguments.tak_repo)
    try:
        model = Model(arguments, device)
    finally:
        os.chdir(current_directory)
    state = torch.load(arguments.init, map_location="cpu")
    # The authors' checkpoint was saved from nn.DataParallel, with a "module." prefix
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)
    return model.to(device)


def make_optimizer(model: nn.Module, arguments: argparse.Namespace):
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if arguments.adam_8bit:
        import bitsandbytes
        return bitsandbytes.optim.Adam8bit(trainable_parameters, lr=arguments.lr, weight_decay=arguments.weight_decay)
    return torch.optim.Adam(trainable_parameters, lr=arguments.lr, weight_decay=arguments.weight_decay)


# Mixed precision on CUDA only (torch 2.5 on MPS falls back to float32 with a warning).
def autocast(arguments: argparse.Namespace):
    if arguments.bf16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if arguments.fp16:
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


# loss_scaler is a GradScaler with --fp16, None otherwise (bf16 and float32 need no loss scaling).
def train_epoch(model, loader, optimizer, criterion, arguments, device, epoch, loss_scaler=None) -> float:
    model.train()
    total_loss, total_files, updates = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    epoch_start = time.perf_counter()
    for batch_index, (batch_x, batch_y) in enumerate(loader, start=1):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.view(-1).long().to(device, non_blocking=True)
        with autocast(arguments):
            batch_out = model(batch_x)
        batch_loss = criterion(batch_out.float(), batch_y)
        if loss_scaler is None:
            (batch_loss / arguments.accumulation).backward()
        else:
            loss_scaler.scale(batch_loss / arguments.accumulation).backward()
        total_loss += batch_loss.item() * batch_x.size(0)
        total_files += batch_x.size(0)
        if batch_index % arguments.accumulation == 0 or batch_index == len(loader):
            if loss_scaler is None:
                optimizer.step()
            else:
                loss_scaler.step(optimizer)  # skipped when the scaled gradients overflowed
                loss_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates % arguments.log_every == 0:
                seconds_per_batch = (time.perf_counter() - epoch_start) / batch_index
                print(f"[epoch {epoch}] batch {batch_index}/{len(loader)}  loss {total_loss / total_files:.4f}  "
                      f"{seconds_per_batch:.2f} s/batch  peak GPU {peak_memory_gib(device):.2f} GiB",
                      flush=True)
    return total_loss / total_files


@torch.no_grad()
def validation_loss(model, loader, criterion, arguments, device) -> float:
    model.eval()
    total_loss, total_files = 0.0, 0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.view(-1).long().to(device, non_blocking=True)
        with autocast(arguments):
            batch_out = model(batch_x)
        total_loss += criterion(batch_out.float(), batch_y).item() * batch_x.size(0)
        total_files += batch_x.size(0)
    return total_loss / total_files



# ================================================================ fixed number of updates (étape 7)


# Rows (path, label, source) of a list written by build_spoofceleb_protocol.py; racine asvspoof is
# read under la_root, racine spoofceleb under extra_root.
def read_file_list(list_path: Path, la_root: Path, extra_root: Path | None) -> list[tuple[str, int, str]]:
    roots = {"asvspoof": la_root, "spoofceleb": extra_root}
    with open(list_path) as list_file:
        return [(str(roots[row["racine"]] / row["chemin"]), int(row["label"]), row["racine"])
                for row in csv.DictReader(list_file)]


# ASVspoof 2019 LA train as (path, label, source) rows, from the protocol of --corpus or of --la-root.
def asvspoof_train_files(arguments: argparse.Namespace) -> list[tuple[str, int, str]]:
    if arguments.corpus is not None:
        protocol_path = arguments.corpus / "protocols" / PROTOCOL_DIRECTORY / TRAIN_PROTOCOL
    else:
        protocol_path = arguments.la_root / "ASVspoof2019_LA_cm_protocols" / TRAIN_PROTOCOL
    audio_directory = arguments.la_root.resolve() / "ASVspoof2019_LA_train" / "flac"
    rows = []
    for line in protocol_path.read_text().splitlines():
        fields = line.split()
        rows.append((str(audio_directory / f"{fields[1]}.flac"), int(fields[4] == "bonafide"), "asvspoof"))
    return rows


# Endless stream of indices: shuffled passes over the given indices, one after the other.
class ShuffledPasses:
    def __init__(self, indices: list[int], random_generator: random.Random) -> None:
        self.indices, self.random_generator = list(indices), random_generator
        self.order, self.position = [], 0

    def next(self) -> int:
        if self.position == len(self.order):
            self.order = self.indices[:]
            self.random_generator.shuffle(self.order)
            self.position = 0
        self.position += 1
        return self.order[self.position - 1]


# Batches of every update, as lists of row indices into files (the ASVspoof rows, then the extra rows).
# Fixed by the seed, so a resumed run continues the same stream.
def update_batches(files: list[tuple[str, int, str]], asvspoof_count: int, arguments: argparse.Namespace) -> list[list[int]]:
    random_generator = random.Random(arguments.seed)
    asvspoof_indices = range(asvspoof_count)
    extra_indices = range(asvspoof_count, len(files))
    asvspoof_stream = ShuffledPasses(list(asvspoof_indices), random_generator)
    extra_stream = ShuffledPasses(list(extra_indices), random_generator) if len(extra_indices) else None
    class_streams = {}
    for source, indices in (("asvspoof", asvspoof_indices), ("extra", extra_indices)):
        for label in (0, 1):
            members = [index for index in indices if files[index][1] == label]
            class_streams[source, label] = ShuffledPasses(members, random_generator) if members else None

    files_per_update = arguments.batch_size * arguments.accumulation
    batches = []
    for _ in range(arguments.updates):
        update = [asvspoof_stream.next() for _ in range(files_per_update - arguments.extra_per_update)]
        for _ in range(arguments.extra_per_update):
            if arguments.extra_bonafide_share is None:
                update.append(extra_stream.next())
                continue
            label = int(random_generator.random() < arguments.extra_bonafide_share)
            stream = class_streams["extra", label] or class_streams["asvspoof", label]
            update.append(stream.next())
        random_generator.shuffle(update)
        batches += [update[start:start + arguments.batch_size] for start in range(0, files_per_update, arguments.batch_size)]
    return batches


# The decoded audio at the RMS level of --level-dbfs (degrade_itw.niveau_rms, the "niveau" condition of étape 5,
# also used by finetune_eval.py score --level-dbfs); unchanged without it.
def level_normalized(waveform: np.ndarray, level_dbfs: float | None) -> np.ndarray:
    if level_dbfs is None:
        return waveform
    from degrade_itw import niveau_rms
    return niveau_rms(waveform, dbfs=level_dbfs)


# Names of the arguments of David's augmentation, saved in run.json and compared on a resume
AUGMENTATION_ARGUMENTS = ["noise_bank", "rir_bank", "p_rir", "p_noise", "p_codec", "snr_min", "snr_max"]


# Augmenter of scripts/augment.py on the 80 % training part of each bank (as train_aug.py), or None without banks;
# the 20 % test part is listed in --out.
def make_augmenter(arguments: argparse.Namespace):
    if not (arguments.noise_bank or arguments.rir_bank):
        return None
    from augment import Augmenter, noise_bank, rir_bank
    noise_train = rir_train = None
    if arguments.noise_bank:
        noise_train, noise_test = noise_bank(arguments.noise_bank).split()
        (arguments.out / "bruits_test.txt").write_text("\n".join(noise_test.item_names()) + "\n")
    if arguments.rir_bank:
        rir_train, rir_test = rir_bank(arguments.rir_bank).split()
        (arguments.out / "rir_test.txt").write_text("\n".join(rir_test.item_names()) + "\n")
    augmenter = Augmenter(noise_train, rir_train, p_rir=arguments.p_rir, p_noise=arguments.p_noise,
                          p_codec=arguments.p_codec, snr_db=(arguments.snr_min, arguments.snr_max))
    print(f"Augmentation de David : {len(noise_train) if noise_train is not None else 0} bruits, "
          f"{len(rir_train) if rir_train is not None else 0} RIR (80 % de chaque banque), p_rir {arguments.p_rir:g}, "
          f"p_bruit {arguments.p_noise:g} à {arguments.snr_min:g}-{arguments.snr_max:g} dB, p_codec {arguments.p_codec:g}, "
          f"ffmpeg {augmenter.ffmpeg} (Opus via {augmenter.opus_encoder}), RawBoost algo {arguments.algo}", flush=True)
    return augmenter


# Training input as in Tak's Dataset_ASVspoof2019_train (librosa at 16 kHz, RawBoost, pad to 64 600),
# from full paths; with --level-dbfs, the level is set before RawBoost; David's augmenter, if any, comes last.
class FileListTrainDataset(Dataset):
    def __init__(self, files: list[tuple[str, int, str]], arguments: argparse.Namespace, augmenter=None) -> None:
        self.files, self.arguments, self.augmenter = files, arguments, augmenter

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        import librosa
        from data_utils_SSL import pad, process_Rawboost_feature

        path, label, _ = self.files[index]
        waveform, sample_rate = librosa.load(path, sr=16000)
        waveform = level_normalized(waveform, self.arguments.level_dbfs)
        waveform = process_Rawboost_feature(waveform, sample_rate, self.arguments, self.arguments.algo)
        waveform = pad(waveform, 64600)
        if self.augmenter is not None:
            waveform = self.augmenter(waveform)
        return torch.Tensor(waveform), label


# Selection input of eval_eer.FileSet (no RawBoost, repeat to 64 600), with the level of --level-dbfs set on the
# decoded audio before the crop, as finetune_eval.py score --level-dbfs.
class NormalizedFileSet(Dataset):
    def __init__(self, items, level_dbfs: float) -> None:
        self.items, self.level_dbfs = items, level_dbfs

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        import eval_eer
        import librosa

        utterance, path, label = self.items[index]
        waveform, _ = librosa.load(path, sr=eval_eer.SR)
        duration = len(waveform) / eval_eer.SR
        waveform = eval_eer.pad(eval_eer.crop(level_normalized(waveform, self.level_dbfs), None, None))
        return torch.tensor(waveform, dtype=torch.float32), label, utterance, duration


# EER (%) of the model on the selection list, overall and per source; same input as eval_eer.py.
@torch.no_grad()
def selection_eer(model, selection_files, arguments, device, scores_path: Path | None = None) -> dict[str, float]:
    import eval_eer

    items = [(str(position), path, label) for position, (path, label, _) in enumerate(selection_files)]
    dataset = eval_eer.FileSet(items, None, None) if arguments.level_dbfs is None else NormalizedFileSet(items, arguments.level_dbfs)
    loader = DataLoader(dataset, batch_size=arguments.selection_batch_size,
                        num_workers=arguments.workers, shuffle=False)
    model.eval()
    scores = []
    for batch_x, _, _, _ in loader:
        with autocast(arguments):
            scores.append(model(batch_x.to(device))[:, 1].float().cpu().numpy())
    model.train()
    scores = np.concatenate(scores)
    labels = np.array([label for _, label, _ in selection_files])
    sources = np.array([source for _, _, source in selection_files])
    if scores_path is not None:
        # One row per file of --selection-list, in its order, so the choice can be redone on a subset later
        with open(scores_path, "w", newline="") as scores_file:
            writer = csv.writer(scores_file)
            writer.writerow(["position", "label", "source", "score"])
            writer.writerows(zip(range(len(scores)), labels.tolist(), sources.tolist(), scores.tolist()))
    result = {"all": 100 * eval_eer.compute_eer(labels, scores)}
    for source in sorted(set(sources)):
        result[source] = 100 * eval_eer.compute_eer(labels[sources == source], scores[sources == source])
    return result


# Makes retenu.pth the checkpoint of the best quarter (retenu.json names the quarter it holds): copied
# from quart_<best>.pth when it is not already there.
def sync_kept_checkpoint(out: Path, best: dict | None) -> None:
    kept_path, kept_record_path = out / "retenu.pth", out / "retenu.json"
    if best is None:
        return
    if kept_record_path.exists() and json.loads(kept_record_path.read_text()).get("quarter") == best["quarter"]:
        return
    quarter_path = out / f"quart_{best['quarter']}.pth"
    if not quarter_path.exists():
        raise SystemExit(f"{quarter_path} is missing: retenu.pth cannot be made")
    shutil.copyfile(quarter_path, kept_path.with_suffix(".tmp"))
    os.replace(kept_path.with_suffix(".tmp"), kept_path)
    kept_record_path.write_text(json.dumps(best, indent=2) + "\n")


def save_resume_state(path: Path, model, optimizer, loss_scaler, update: int, best: dict | None) -> None:
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": update, "best": best,
             "loss_scaler": loss_scaler.state_dict() if loss_scaler is not None else None}
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


# Training by a fixed number of updates, with the extra corpus mixed in, quarter checkpoints, the
# selection rule and resuming (see the module docstring).
def train_by_updates(model, arguments: argparse.Namespace, device: str, run_record: dict, run_path: Path) -> None:
    asvspoof_files = asvspoof_train_files(arguments)
    extra_files = read_file_list(arguments.extra_list, arguments.la_root.resolve(), arguments.extra_root) \
        if arguments.extra_per_update else []
    files = asvspoof_files + extra_files
    selection_files = read_file_list(arguments.selection_list, arguments.la_root.resolve(), arguments.extra_root) \
        if arguments.selection_list else []
    for path, _, _ in files + selection_files:
        if not os.path.exists(path):
            raise SystemExit(f"missing audio file: {path}")
    batches = update_batches(files, len(asvspoof_files), arguments)

    optimizer = make_optimizer(model, arguments)
    loss_scaler = torch.amp.GradScaler("cuda") if arguments.fp16 else None
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(arguments.class_weights, device=device))
    resume_path, kept_path = arguments.out / "reprise.pth", arguments.out / "retenu.pth"
    start_update, best = 0, None
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if loss_scaler is not None and state["loss_scaler"] is not None:
            loss_scaler.load_state_dict(state["loss_scaler"])
        start_update, best = state["update"], state["best"]
        run_record = json.loads(run_path.read_text())
        written_level = run_record.get("arguments", {}).get("level_dbfs", "None")
        if written_level != str(arguments.level_dbfs):
            raise SystemExit(f"{resume_path} : run commencé avec --level-dbfs {written_level}, "
                             f"repris avec {arguments.level_dbfs}")
        for name in AUGMENTATION_ARGUMENTS + ["algo"]:
            written = run_record.get("arguments", {}).get(name, "None")
            if written != str(getattr(arguments, name)):
                raise SystemExit(f"{resume_path} : run commencé avec --{name.replace('_', '-')} {written}, "
                                 f"repris avec {getattr(arguments, name)}")
        # Entries written after the resume state are done again
        run_record["curve"] = [point for point in run_record["curve"] if point["update"] <= start_update]
        run_record["selection"] = [record for record in run_record["selection"] if record["update"] <= start_update]
        sync_kept_checkpoint(arguments.out, best)
        run_record.setdefault("resumes", []).append({"at_update": start_update, "at": datetime.now().isoformat(timespec="seconds")})
        print(f"Resumed from {resume_path} at update {start_update}", flush=True)
    else:
        seen = {}
        for batch in batches:
            for index in batch:
                key = f"{files[index][2]}_{'bonafide' if files[index][1] else 'spoof'}"
                seen[key] = seen.get(key, 0) + 1
        run_record.update({
            "files": {"asvspoof_train": len(asvspoof_files), "extra": len(extra_files), "selection": len(selection_files)},
            "updates": arguments.updates, "files_seen": seen, "curve": [], "selection": [],
        })
    run_path.write_text(json.dumps(run_record, indent=2) + "\n")
    quarter_updates = {round(arguments.updates * quarter / arguments.quarters): quarter
                       for quarter in range(1, arguments.quarters + 1)}
    print(f"{len(asvspoof_files)} ASVspoof train files, {len(extra_files)} extra files, {arguments.updates} updates of "
          f"{arguments.batch_size * arguments.accumulation} files, selection on {len(selection_files)} files", flush=True)
    if arguments.level_dbfs is not None:
        print(f"Niveau RMS imposé : {arguments.level_dbfs:g} dBFS (entraînement avant RawBoost, et sélection)", flush=True)

    augmenter = make_augmenter(arguments)
    sampler_batches = batches[start_update * arguments.accumulation:]
    loader = DataLoader(FileListTrainDataset(files, arguments, augmenter), batch_sampler=sampler_batches,
                        num_workers=arguments.workers, pin_memory=device == "cuda")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    update, logged_loss, logged_files = start_update, 0.0, 0
    window_start = time.perf_counter()
    for batch_index, (batch_x, batch_y) in enumerate(loader, start=1):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.view(-1).long().to(device, non_blocking=True)
        with autocast(arguments):
            batch_out = model(batch_x)
        batch_loss = criterion(batch_out.float(), batch_y)
        if loss_scaler is None:
            (batch_loss / arguments.accumulation).backward()
        else:
            loss_scaler.scale(batch_loss / arguments.accumulation).backward()
        logged_loss += batch_loss.item() * batch_x.size(0)
        logged_files += batch_x.size(0)
        if batch_index % arguments.accumulation:
            continue
        if loss_scaler is None:
            optimizer.step()
        else:
            loss_scaler.step(optimizer)
            loss_scaler.update()
        optimizer.zero_grad(set_to_none=True)
        update += 1

        if update % arguments.log_every == 0:
            seconds = time.perf_counter() - window_start
            run_record["curve"].append({"update": update, "train_loss": round(logged_loss / logged_files, 6),
                                        "files_per_second": round(logged_files / seconds, 2)})
            print(f"update {update}/{arguments.updates}  loss {logged_loss / logged_files:.4f}  "
                  f"{logged_files / seconds:.1f} files/s  peak GPU {peak_memory_gib(device):.2f} GiB", flush=True)
            logged_loss, logged_files, window_start = 0.0, 0, time.perf_counter()

        if update in quarter_updates:
            quarter = quarter_updates[update]
            quarter_path = arguments.out / f"quart_{quarter}.pth"
            torch.save(model.state_dict(), quarter_path)
            record = {"quarter": quarter, "update": update}
            if selection_files:
                selection_start = time.perf_counter()
                record.update({f"eer_{name}": round(value, 4) for name, value in
                               selection_eer(model, selection_files, arguments, device,
                                             arguments.out / f"selection_scores_q{quarter}.csv").items()})
                record["minutes"] = round((time.perf_counter() - selection_start) / 60, 1)
                if best is None or record["eer_all"] < best["eer_all"]:
                    best = record
            run_record["selection"].append(record)
            print(f"quarter {quarter} (update {update}): {record}", flush=True)
            # Resume state first, then the kept checkpoint: a cut in between is repaired by sync_kept_checkpoint
            run_record["best"] = best
            run_path.write_text(json.dumps(run_record, indent=2) + "\n")
            save_resume_state(resume_path, model, optimizer, loss_scaler, update, best)
            sync_kept_checkpoint(arguments.out, best)
            if not arguments.keep_quarter_checkpoints:
                quarter_path.unlink(missing_ok=True)
        elif update % arguments.resume_every == 0:
            run_record["best"] = best
            run_path.write_text(json.dumps(run_record, indent=2) + "\n")
            save_resume_state(resume_path, model, optimizer, loss_scaler, update, best)

    if update != arguments.updates:
        raise SystemExit(f"stopped at update {update} of {arguments.updates}")
    run_record["best"] = best
    run_record["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run_record["peak_gpu_gib"] = round(peak_memory_gib(device), 2)
    run_path.write_text(json.dumps(run_record, indent=2) + "\n")
    resume_path.unlink()
    if not arguments.keep_quarter_checkpoints:
        for quarter_path in arguments.out.glob("quart_*.pth"):
            quarter_path.unlink()
    print(f"Done: kept quarter {best['quarter'] if best else '-'} as {kept_path}", flush=True)


def main() -> None:
    arguments = parse_arguments()
    sys.path.insert(0, str(arguments.tak_repo.resolve()))
    from core_scripts.startup_config import set_random_seed
    from data_utils_SSL import Dataset_ASVspoof2019_train, genSpoof_list
    if arguments.corpus is None and arguments.updates is None:
        raise SystemExit("--corpus is needed without --updates")

    set_random_seed(arguments.seed, arguments)
    device = arguments.device or detect_device()
    if device != "cuda" and (arguments.bf16 or arguments.fp16 or arguments.adam_8bit):
        raise SystemExit("--bf16, --fp16 and --adam-8bit need CUDA: on a Mac (MPS), train in float32 with plain Adam")
    # Native bfloat16 needs compute capability 8.0 (Ampere) or more; is_bf16_supported() also counts emulation
    if arguments.bf16 and torch.cuda.get_device_capability()[0] < 8:
        raise SystemExit(f"{torch.cuda.get_device_name(0)} has no native bfloat16: use --fp16")
    arguments.out.mkdir(parents=True, exist_ok=True)
    run_path = arguments.out / "run.json"
    if arguments.updates is not None and run_path.exists() and json.loads(run_path.read_text()).get("finished_at"):
        print(f"{arguments.out}: run already finished ({run_path})", flush=True)
        return
    run_record = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "arguments": {name: str(value) for name, value in vars(arguments).items() if name not in RAWBOOST_DEFAULTS},
        "rawboost_parameters": RAWBOOST_DEFAULTS,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "torch": torch.__version__,
        "epochs": [],
    }

    model = build_model(arguments, device)
    if arguments.freeze_feature_extractor:
        wav2vec = model.ssl_model.model
        wav2vec.feature_grad_mult = 0.0  # fairseq then runs the feature extractor under torch.no_grad()
        for parameter in wav2vec.feature_extractor.parameters():
            parameter.requires_grad = False
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model loaded from {arguments.init}: {total:,} parameters, {trainable:,} trained", flush=True)
    run_record["parameters"] = {"total": total, "trained": trainable}

    if arguments.updates is not None:
        train_by_updates(model, arguments, device, run_record, run_path)
        return

    protocol_directory = arguments.corpus / "protocols" / PROTOCOL_DIRECTORY
    train_labels, train_files = genSpoof_list(str(protocol_directory / TRAIN_PROTOCOL), is_train=True, is_eval=False)
    dev_labels, dev_files = genSpoof_list(str(protocol_directory / DEV_PROTOCOL), is_train=False, is_eval=False)
    # Like main_SSL_LA.py, RawBoost is applied to both sets
    train_set = Dataset_ASVspoof2019_train(arguments, list_IDs=train_files, labels=train_labels,
                                           base_dir=f"{arguments.la_root.resolve()}/ASVspoof2019_LA_train/",
                                           algo=arguments.algo)
    dev_set = Dataset_ASVspoof2019_train(arguments, list_IDs=dev_files, labels=dev_labels,
                                         base_dir=f"{arguments.la_root.resolve()}/ASVspoof2019_LA_dev/",
                                         algo=arguments.algo)
    train_loader = DataLoader(train_set, batch_size=arguments.batch_size, num_workers=arguments.workers,
                              shuffle=True, drop_last=True, pin_memory=device == "cuda", persistent_workers=True)
    dev_loader = DataLoader(dev_set, batch_size=arguments.batch_size, num_workers=arguments.workers,
                            shuffle=False, pin_memory=device == "cuda", persistent_workers=True)
    print(f"{len(train_files)} training files, {len(dev_files)} validation files, "
          f"{len(train_loader)} batches per epoch, update every {arguments.accumulation}", flush=True)
    run_record["files"] = {"train": len(train_files), "dev": len(dev_files)}

    optimizer = make_optimizer(model, arguments)
    loss_scaler = torch.amp.GradScaler("cuda") if arguments.fp16 else None
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(arguments.class_weights, device=device))
    run_path.write_text(json.dumps(run_record, indent=2) + "\n")

    for epoch in range(arguments.start_epoch, arguments.start_epoch + arguments.num_epochs):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        epoch_start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, arguments, device, epoch, loss_scaler)
        train_seconds = time.perf_counter() - epoch_start
        dev_loss = validation_loss(model, dev_loader, criterion, arguments, device)
        checkpoint_path = arguments.out / f"epoch_{epoch}.pth"
        torch.save(model.state_dict(), checkpoint_path)
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "dev_loss": round(dev_loss, 6),
            "train_minutes": round(train_seconds / 60, 1),
            "total_minutes": round((time.perf_counter() - epoch_start) / 60, 1),
            "peak_gpu_gib": round(peak_memory_gib(device), 2),
            "checkpoint": str(checkpoint_path),
        }
        run_record["epochs"].append(epoch_record)
        run_path.write_text(json.dumps(run_record, indent=2) + "\n")
        print(f"epoch {epoch}: train loss {train_loss:.4f}, dev loss {dev_loss:.4f}, "
              f"{epoch_record['total_minutes']} min, peak GPU {epoch_record['peak_gpu_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()
