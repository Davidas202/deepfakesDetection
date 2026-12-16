"""C1. Time-averaged embeddings on a stratified subset (no training).

Subset: at most --max-per-class clips per corpus and class; ML-ITW diagnostic part stratified by
language, ASVspoof by attack type. Representations, each averaged over time:
  conv    output of the convolutional encoder of XLS-R (512)
  l4 ... l24  output of transformer layers 4, 8, 12, 16, 20, 24 (1024; before the final layer norm)
  aasist  last hidden vector of AASIST, the input of its output layer (160; fine-tuned model only)
--model finetune : XLS-R inside Best_LA_model_for_DF.pth (and the model score, for checking)
--model pretrained : xlsr2_300m.pt, not fine-tuned (no AASIST)

Writes <out>/C1_embeddings/<model>/index.parquet (uid + metadata, row order) and one <rep>.npy per
representation, aligned on index.parquet. Batches are cached and the run resumes.
--uids-file takes the clips from a list (any corpus, e.g. the samples of sample_corpus.py) instead of
the C1 subset; --name changes the output folder (<out>/<name>/<model>/), so C1 is never overwritten.

Example:
  python analysis/extract_embeddings.py --limit 50
  python analysis/extract_embeddings.py --model finetune
  python analysis/extract_embeddings.py --model pretrained
  python analysis/extract_embeddings.py --uids-file <out>/E2_echantillons/analyse.parquet --name E4_plongements/analyse
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import common


INDEX_COLUMNS = ["uid", "corpus", "label", "speaker", "language", "platform", "attack", "duree_s", "partie"]
# SpoofCeleb columns, kept in the index when the manifest has them (add_spoofceleb.py)
OPTIONAL_INDEX_COLUMNS = ["video", "cle_segment", "seau", "locuteur_complet", "famille"]



# ================================================================ activation hooks


# Forward hooks storing the time-averaged activations of the current batch, keyed by representation.
class ActivationRecorder:
    def __init__(self, wav2vec_model: torch.nn.Module, aasist_model: torch.nn.Module | None = None) -> None:
        self.activations: dict[str, torch.Tensor] = {}
        self.hook_handles: list[Any] = []

        self.hook_handles.append(
            wav2vec_model.feature_extractor.register_forward_hook(self._record_convolution))

        for layer_number in common.TRANSFORMER_LAYERS:
            transformer_layer = wav2vec_model.encoder.layers[layer_number - 1]
            self.hook_handles.append(
                transformer_layer.register_forward_hook(self._transformer_layer_hook(f"l{layer_number}")))

        if aasist_model is not None:
            self.hook_handles.append(
                aasist_model.out_layer.register_forward_pre_hook(self._record_aasist_hidden_vector))

    # Convolutional encoder output is batch x channels x time
    def _record_convolution(self, module: torch.nn.Module, inputs: Any, output: torch.Tensor) -> None:
        self.activations["conv"] = output.float().mean(dim=2)

    # Transformer layer output is (time x batch x channels, attention)
    def _transformer_layer_hook(self, name: str) -> Callable[..., None]:
        def record_transformer_layer(module: torch.nn.Module, inputs: Any, output: tuple) -> None:
            self.activations[name] = output[0].float().mean(dim=0)
        return record_transformer_layer

    # Input of the AASIST output layer: batch x 160, already pooled over time
    def _record_aasist_hidden_vector(self, module: torch.nn.Module, inputs: tuple) -> None:
        self.activations["aasist"] = inputs[0].float()

    # Returns the activations of the last batch as float32 arrays and clears them.
    def pop(self) -> dict[str, np.ndarray]:
        batch_activations = {name: tensor.cpu().numpy().astype(np.float32)
                             for name, tensor in self.activations.items()}
        self.activations = {}
        return batch_activations



# ================================================================ models


def load_pretrained_wav2vec(ssl_repository: str | Path, device: str) -> torch.nn.Module:
    import fairseq

    checkpoint_path = str(Path(ssl_repository) / "xlsr2_300m.pt")
    models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([checkpoint_path])
    return models[0].to(device).eval()


# Loads the requested model, attaches the hooks and returns (recorder, batch forward function, device).
# The forward function returns the model score for the fine-tuned model, a placeholder otherwise.
def prepare_model(
    arguments: argparse.Namespace,
) -> tuple[ActivationRecorder, Callable[[torch.Tensor], torch.Tensor], str]:
    device = common.detect_device(arguments.device)

    if arguments.model == "finetune":
        model, device = common.load_model(arguments)
        recorder = ActivationRecorder(model.ssl_model.model, model)

        def forward_batch(waveforms: torch.Tensor) -> torch.Tensor:
            return model(waveforms)[:, 1]
    else:
        wav2vec_model = load_pretrained_wav2vec(arguments.ssl_repo, device)
        recorder = ActivationRecorder(wav2vec_model)

        def forward_batch(waveforms: torch.Tensor) -> torch.Tensor:
            return wav2vec_model(waveforms, mask=False, features_only=True)["x"][:, 0, 0]

    return recorder, forward_batch, device



# ================================================================ cache


def cached_uids(cache_folder: Path) -> set[str]:
    uids: set[str] = set()
    for part_file in sorted(cache_folder.glob("part_*.npz")):
        uids.update(np.load(part_file, allow_pickle=True)["uid"].tolist())
    return uids


def empty_buffer() -> dict[str, list]:
    return {"uid": [], "score": []}


# Writes the buffered batches as one .npz part (atomic rename).
def save_embedding_part(cache_folder: Path, part_number: int, buffer: dict[str, list]) -> None:
    arrays = {
        name: np.array(values, dtype=object) if name == "uid" else np.concatenate(values)
        for name, values in buffer.items()
    }
    temporary_path = cache_folder / f"part_{part_number:05d}.tmp.npz"
    np.savez(temporary_path, **arrays)
    temporary_path.rename(cache_folder / f"part_{part_number:05d}.npz")


# transform (étape 13) is applied to each decoded waveform before the crop, e.g. the RMS level of degrade_itw.niveau_rms.
def extract_into_cache(clips_to_extract: pd.DataFrame, cache_folder: Path, arguments: argparse.Namespace,
                       transform: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
    recorder, forward_batch, device = prepare_model(arguments)
    print("Appareil :", device)
    loader = common.make_audio_loader(clips_to_extract.chemin.tolist(), arguments.batch, arguments.workers, transform)

    buffer, buffered_clip_count = empty_buffer(), 0
    part_number = len(list(cache_folder.glob("part_*.npz")))

    with torch.no_grad():
        for waveforms, row_positions in tqdm(loader, desc="Embeddings"):
            batch_scores = forward_batch(waveforms.to(device)).float().cpu().numpy().ravel()
            batch_activations = recorder.pop()

            buffer["uid"] += clips_to_extract.uid.iloc[row_positions.numpy()].tolist()
            buffer["score"].append(batch_scores)
            for name, activations in batch_activations.items():
                buffer.setdefault(name, []).append(activations)
            buffered_clip_count += len(waveforms)

            if buffered_clip_count >= arguments.save_every:
                save_embedding_part(cache_folder, part_number, buffer)
                part_number += 1
                buffer, buffered_clip_count = empty_buffer(), 0

    if buffered_clip_count:
        save_embedding_part(cache_folder, part_number, buffer)


# Gathers every cached part into one array per representation, in the row order of the subset.
def assemble_from_cache(cache_folder: Path, subset: pd.DataFrame) -> dict[str, np.ndarray]:
    row_of_uid = {uid: row for row, uid in enumerate(subset.uid)}
    arrays: dict[str, np.ndarray] = {}

    for part_file in sorted(cache_folder.glob("part_*.npz")):
        part = np.load(part_file, allow_pickle=True)
        rows = np.array([row_of_uid.get(uid, -1) for uid in part["uid"].tolist()])
        in_subset = rows >= 0

        for name in part.files:
            if name == "uid":
                continue
            if name not in arrays:
                arrays[name] = np.full((len(subset),) + part[name].shape[1:], np.nan, dtype=np.float32)
            arrays[name][rows[in_subset]] = part[name][in_subset]

    return arrays



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), with_model_options=True)
    parser.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    parser.add_argument("--corpora", default="asv19_train,asv19_eval,itw,mlitw")
    parser.add_argument("--max-per-class", type=int, default=3000)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--uids-file", default=None, help="liste d'extraits (.parquet ou .csv, colonne uid)")
    parser.add_argument("--name", default="C1_embeddings", help="dossier de sortie dans <out>")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()

    # ---- subset and its index
    manifest = common.load_manifest(arguments)
    if arguments.uids_file:
        wanted_uids = set(common.read_uid_list(arguments.uids_file))
        subset = manifest[manifest.uid.isin(wanted_uids)].sort_values("uid").reset_index(drop=True)
        if len(subset) != len(wanted_uids):
            raise SystemExit(f"{len(wanted_uids) - len(subset)} extraits de la liste absents du manifeste")
    else:
        manifest = manifest[manifest.corpus.isin(arguments.corpora.split(","))]
        subset = common.embedding_subset(manifest, arguments.max_per_class, arguments.seed)
    output_directory = common.output_subdirectory(arguments, *Path(arguments.name).parts, arguments.model)
    index_columns = INDEX_COLUMNS + [column for column in OPTIONAL_INDEX_COLUMNS if column in subset]
    common.write_parquet(subset[index_columns], output_directory / "index.parquet")
    print(subset.groupby(["corpus", "label"]).size().unstack().to_string())

    # ---- extraction of the clips not cached yet
    model_tag = Path(arguments.weights).stem if arguments.model == "finetune" else "xlsr2_300m"
    cache_folder = common.cache_directory(arguments, f"embeddings_{model_tag}")
    clips_to_extract = subset[~subset.uid.isin(cached_uids(cache_folder))]
    print(f"Embeddings ({arguments.model}) : {len(subset)} extraits, {len(clips_to_extract)} à calculer")

    if len(clips_to_extract):
        extract_into_cache(clips_to_extract, cache_folder, arguments)

    # ---- assemble in the order of index.parquet
    arrays = assemble_from_cache(cache_folder, subset)
    for name, values in arrays.items():
        missing_clip_count = np.isnan(values.reshape(len(values), -1)).all(axis=1).sum()
        if missing_clip_count:
            raise SystemExit(f"{name} : {missing_clip_count} extraits manquants, relance le script")
        np.save(output_directory / f"{name}.npy", values)

    # ---- check against score.py
    if arguments.model == "finetune" and "score" in manifest and manifest.score.notna().any():
        reference_scores = subset.uid.map(manifest.set_index("uid").score)
        has_reference = reference_scores.notna().to_numpy()
        if has_reference.any():
            largest_gap = np.abs(arrays["score"][has_reference] - reference_scores[has_reference].to_numpy()).max()
            print(f"Écart max avec score.py : {largest_gap:.4f}")

    print("Représentations :", {name: values.shape for name, values in arrays.items()})
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
