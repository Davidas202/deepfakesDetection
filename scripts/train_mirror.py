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
"""

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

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
    argument_parser.add_argument("--corpus", type=Path, required=True, help="directory written by build_protocol.py")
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
    argument_parser.add_argument("--adam-8bit", action="store_true")
    argument_parser.add_argument("--freeze-feature-extractor", action="store_true")
    argument_parser.add_argument("--bf16", action="store_true")
    argument_parser.add_argument("--fp16", action="store_true",
                                 help="float16 mixed precision with loss scaling, for GPUs without bfloat16 (T4)")
    argument_parser.add_argument("--log-every", type=int, default=100, help="print progress every N updates")
    argument_parser.add_argument("--note", default="", help="why this run was made, saved in run.json")
    arguments = argument_parser.parse_args()
    if arguments.bf16 and arguments.fp16:
        argument_parser.error("choose --bf16 or --fp16, not both")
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


def main() -> None:
    arguments = parse_arguments()
    sys.path.insert(0, str(arguments.tak_repo.resolve()))
    from core_scripts.startup_config import set_random_seed
    from data_utils_SSL import Dataset_ASVspoof2019_train, genSpoof_list

    set_random_seed(arguments.seed, arguments)
    device = detect_device()
    if device != "cuda" and (arguments.bf16 or arguments.fp16 or arguments.adam_8bit):
        raise SystemExit("--bf16, --fp16 and --adam-8bit need CUDA: on a Mac (MPS), train in float32 with plain Adam")
    # Native bfloat16 needs compute capability 8.0 (Ampere) or more; is_bf16_supported() also counts emulation
    if arguments.bf16 and torch.cuda.get_device_capability()[0] < 8:
        raise SystemExit(f"{torch.cuda.get_device_name(0)} has no native bfloat16: use --fp16")
    arguments.out.mkdir(parents=True, exist_ok=True)
    run_path = arguments.out / "run.json"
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
