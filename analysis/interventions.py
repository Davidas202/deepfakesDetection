"""Étape 5. Interventions on the input, scored by the model (<out>/E5_interventions/).

Clips: E2_echantillons/intervention.parquet (1 000 bona fide and 1 000 spoofed clips per corpus: ASVspoof
eval, SpoofCeleb train, In-the-Wild, ML-ITW diagnostic). Each condition transforms the decoded audio
(16 kHz) of every clip, the same way for both classes, before the usual crop / repeat to 64 600 samples:
  ref          nothing
  silence_1s   1 s of digital silence added at the start
  vad          speech kept from the first to the last speech of Silero VAD (piste B)
  niveau       RMS level set to -23 dBFS (piste B)
  bande_8k     resampled to 8 kHz and back: nothing above 4 kHz (piste B)
  aac32        AAC at 32 kb/s with ffmpeg (piste B encoder)
  opus32       Opus at 32 kb/s with ffmpeg (piste B encoder)
  bruit_rsb20  white Gaussian noise at 20 dB SNR (provisional: to align with David's noise setting)
Per checkpoint, condition, corpus and class: mean score and mean shift from ref (same clips), EER with its
95 % interval (bootstrap over speakers), and the share of bona fide rejected / spoofs accepted at the
threshold: the EER threshold of ASVspoof 2019 eval of A3 for Best_LA_model_for_DF (score.py scores in the
manifest), otherwise the EER threshold of the checkpoint on the ASVspoof eval clips of this sample (ref).
Scores are cached per checkpoint and condition (<out>/E5_interventions/scores/), so a run resumes.

Example:
  python analysis/interventions.py --ssl-repo ... --weights poids/Best_LA_model_for_DF.pth \
      --extra-weights sans_silences=runs/mirror_no_silence/epoch_2.pth --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import common


CONDITION_NAMES = ["ref", "silence_1s", "vad", "niveau", "bande_8k", "aac32", "opus32", "bruit_rsb20"]
NOISE_SNR_DB = 20.0
CORPUS_ORDER = ["asv19_eval", "scl_train", "itw", "mlitw"]



# ================================================================ transformations


def stable_seed(uid: str) -> int:
    return int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "little")


def add_leading_silence(waveform: np.ndarray, uid: str) -> np.ndarray:
    return np.concatenate([np.zeros(common.SAMPLE_RATE, dtype=np.float32), waveform])


# White Gaussian noise at a fixed SNR relative to the clip's mean power; the same noise for a given clip.
def add_noise(waveform: np.ndarray, uid: str) -> np.ndarray:
    signal_power = float(np.mean(waveform ** 2)) + 1e-12
    noise = np.random.default_rng(stable_seed(uid)).standard_normal(len(waveform)).astype(np.float32)
    noise *= np.sqrt(signal_power / 10 ** (NOISE_SNR_DB / 10))
    return waveform + noise


# Transformation of each condition, as f(waveform, uid); the codecs and VAD come from degrade_itw.py.
def condition_transforms() -> dict[str, Callable[[np.ndarray, str], np.ndarray]]:
    import degrade_itw

    def ignoring_uid(transform: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray, str], np.ndarray]:
        return lambda waveform, uid: transform(waveform)

    return {
        "ref": lambda waveform, uid: waveform,
        "silence_1s": add_leading_silence,
        "vad": ignoring_uid(degrade_itw.vad),
        "niveau": ignoring_uid(degrade_itw.niveau_rms),
        "bande_8k": ignoring_uid(degrade_itw.bande_8k),
        "aac32": ignoring_uid(degrade_itw.aac("32k")),
        "opus32": ignoring_uid(degrade_itw.opus("32k")),
        "bruit_rsb20": add_noise,
    }


class TransformedAudioDataset:
    def __init__(self, uids: list[str], paths: list[str], condition: str) -> None:
        self.uids, self.paths, self.condition = uids, paths, condition
        self.transform = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        if self.transform is None:  # built in each loader worker (ffmpeg paths, Silero model)
            self.transform = condition_transforms()[self.condition]
        waveform, _, _ = common.read_waveform(self.paths[position], common.SAMPLE_RATE)
        waveform = self.transform(np.asarray(waveform, dtype=np.float32), self.uids[position])
        padded = common.eval_eer.pad(np.asarray(waveform, dtype=np.float32))
        return torch.tensor(padded, dtype=torch.float32), position



# ================================================================ scores


def score_condition(model: torch.nn.Module, device: str, clips: pd.DataFrame, condition: str,
                    arguments: argparse.Namespace) -> pd.DataFrame:
    dataset = TransformedAudioDataset(clips.uid.tolist(), clips.chemin.tolist(), condition)
    loader = DataLoader(dataset, batch_size=arguments.batch, shuffle=False, num_workers=arguments.workers)
    scores = np.full(len(clips), np.nan, dtype=np.float32)
    with torch.no_grad():
        for waveforms, positions in tqdm(loader, desc=condition):
            scores[positions.numpy()] = model(waveforms.to(device))[:, 1].float().cpu().numpy().ravel()
    return pd.DataFrame({"uid": clips.uid.to_numpy(), "score": scores})


def scores_for_checkpoint(name: str, weights: str, clips: pd.DataFrame, conditions: list[str],
                          arguments: argparse.Namespace, scores_directory: Path) -> pd.DataFrame:
    model, device = None, None
    frames = []
    for condition in conditions:
        path = scores_directory / f"{name}_{condition}.parquet"
        cached = pd.read_parquet(path) if path.exists() else pd.DataFrame({"uid": [], "score": []})
        # A clip's score depends on the clip only (the noise is seeded by its uid): score the clips missing
        # from the cache, e.g. after the sample changed, and keep the others
        missing = clips[~clips.uid.isin(set(cached.uid))]
        if len(missing):
            print(f"{name} / {condition} : {len(missing)} extraits à noter ({len(cached)} en cache)", flush=True)
            if model is None:
                device = common.detect_device(arguments.device)
                model = common.eval_eer.build_model(arguments.ssl_repo, weights, device)
            cached = pd.concat([cached, score_condition(model, device, missing, condition, arguments)], ignore_index=True)
            common.write_parquet(cached, path)
        scores = cached[cached.uid.isin(set(clips.uid))]
        frames.append(scores.assign(modele=name, condition=condition))
    return pd.concat(frames, ignore_index=True)



# ================================================================ effects


def effect_table(scores: pd.DataFrame, clips: pd.DataFrame, thresholds: dict[str, float],
                 bootstrap_draws: int, seed: int) -> pd.DataFrame:
    scored = scores.merge(clips[["uid", "corpus", "label", "speaker"]], on="uid")
    reference = scored[scored.condition == "ref"].set_index(["modele", "uid"]).score
    scored["deplacement"] = scored.score.to_numpy() - reference.reindex(
        pd.MultiIndex.from_frame(scored[["modele", "uid"]])).to_numpy()

    rows = []
    for (model_name, condition, corpus), group in scored.groupby(["modele", "condition", "corpus"]):
        threshold = thresholds[model_name]
        row = {"modele": model_name, "condition": condition, "corpus": corpus, "seuil": threshold}
        for label in (1, 0):
            class_rows = group[group.label == label]
            row[f"score_moyen_{common.CLASS_NAME[label]}"] = class_rows.score.mean()
            row[f"deplacement_{common.CLASS_NAME[label]}"] = class_rows.deplacement.mean()
        row["vrais_rejetes"] = float((group[group.label == 1].score < threshold).mean())
        row["faux_acceptes"] = float((group[group.label == 0].score >= threshold).mean())
        statistics = {"eer": common.compute_eer(group.label, group.score)}
        if bootstrap_draws:
            statistics["eer_ic_bas"], statistics["eer_ic_haut"], _ = common.speaker_bootstrap(
                group, lambda draw: common.compute_eer(draw.label, draw.score), bootstrap_draws, seed)
        rows.append({**row, **statistics})
    table = pd.DataFrame(rows)
    reference_eer = table[table.condition == "ref"].set_index(["modele", "corpus"]).eer
    table["delta_eer"] = table.eer.to_numpy() - reference_eer.reindex(
        pd.MultiIndex.from_frame(table[["modele", "corpus"]])).to_numpy()
    return table



# ================================================================ figure and summary


def plot_score_shifts(table: pd.DataFrame, model_name: str, conditions: list[str], path: Path, pyplot: ModuleType) -> None:
    rows = table[(table.modele == model_name) & (table.condition != "ref")]
    corpora = [corpus for corpus in CORPUS_ORDER if corpus in set(rows.corpus)]
    shown_conditions = [condition for condition in conditions if condition != "ref"]
    figure, axes = pyplot.subplots(1, len(corpora), figsize=(3.6 * len(corpora), 3.4), sharey=True, squeeze=False)
    positions = np.arange(len(shown_conditions))
    for axis, corpus in zip(axes[0], corpora):
        corpus_rows = rows[rows.corpus == corpus].set_index("condition").reindex(shown_conditions)
        for offset, label in ((-0.18, 1), (0.18, 0)):
            axis.bar(positions + offset, corpus_rows[f"deplacement_{common.CLASS_NAME[label]}"], width=0.36,
                     color=common.CLASS_COLOR[label], label=common.CLASS_NAME_PLURAL[label])
        axis.axhline(0, color="#52514e", linewidth=0.8)
        axis.set_xticks(positions, shown_conditions, rotation=60, fontsize=7)
        axis.set_title(common.CORPUS_NAME[corpus])
    axes[0][0].set_ylabel("déplacement moyen du score")
    axes[0][0].legend(fontsize=7)
    figure.suptitle(f"Étape 5, déplacement du score par intervention ({model_name})")
    figure.savefig(path)
    pyplot.close(figure)


def write_summary(arguments: argparse.Namespace, table: pd.DataFrame, models: dict[str, str], conditions: list[str],
                  counts: str) -> None:
    sections = []
    for model_name in models:
        model_rows = table[table.modele == model_name]
        corpora = [corpus for corpus in CORPUS_ORDER if corpus in set(model_rows.corpus)]
        lines = [f"### {model_name} (seuil {model_rows.seuil.iloc[0]:.3f})", "",
                 "| Condition | Corpus | EER % [IC] | Δ EER (pts) | Déplacement vrais | Déplacement faux "
                 "| Vrais rejetés % | Faux acceptés % |", "|---|---|---|---|---|---|---|---|"]
        for condition in conditions:
            for corpus in corpora:
                row = model_rows[(model_rows.condition == condition) & (model_rows.corpus == corpus)]
                if row.empty:
                    continue
                row = row.iloc[0]
                lines.append(f"| {condition} | {common.CORPUS_NAME[corpus]} | {common.format_with_interval(row, 'eer')} | "
                             f"{100 * row.delta_eer:+.1f} | {row.deplacement_vrai:+.2f} | {row.deplacement_faux:+.2f} | "
                             f"{100 * row.vrais_rejetes:.1f} | {100 * row.faux_acceptes:.1f} |")
        sections.append("\n".join(lines) + f"\n\n- Figure : `E5_interventions/deplacement_scores_{model_name}.png`.")

    common.write_summary_fragment(arguments, "50_interventions", f"""
## Étape 5, interventions sur l'entrée

- Extraits : {counts}. ASVspoof eval (et non train) pour ASVspoof.
- Chaque condition transforme l'audio décodé (16 kHz) de tous les extraits, vrais et faux, avant la coupe à
  64 600 échantillons : silence_1s (1 s de silence numérique au début), vad (Silero, piste B), niveau (−23 dBFS),
  bande_8k (aller-retour à 8 kHz), aac32 et opus32 (ffmpeg, 32 kb/s), bruit_rsb20 (bruit blanc gaussien à
  {NOISE_SNR_DB:.0f} dB de RSB ; réglage provisoire, à aligner sur celui de David).
- Déplacement = moyenne, sur les mêmes extraits, du score avec l'intervention moins le score de ref.
- Seuil : EER d'ASVspoof 2019 eval (A3) pour Best_LA_model_for_DF ; pour les autres modèles, EER de leurs scores
  ref sur les extraits ASVspoof eval de cet échantillon. IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages).

{chr(10).join(sections)}
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), with_model_options=True)
    parser.add_argument("--extra-weights", nargs="*", default=[], help="autres checkpoints, nom=chemin")
    parser.add_argument("--conditions", default=",".join(CONDITION_NAMES))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--max-per-class", type=int, default=None, help="essai : N extraits par corpus et par classe")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, "E5_interventions")
    scores_directory = common.output_subdirectory(arguments, "E5_interventions", "scores")
    conditions = arguments.conditions.split(",")

    manifest = common.load_manifest(arguments)
    clips = pd.read_parquet(common.output_root(arguments) / "E2_echantillons" / "intervention.parquet")
    clips["chemin"] = clips.uid.map(manifest.set_index("uid").chemin)
    clips = clips.assign(speaker=common.corpus_speaker(clips))
    if arguments.max_per_class:
        clips = clips.sort_values("uid").groupby(["corpus", "label"]).head(arguments.max_per_class).reset_index(drop=True)

    models = {Path(arguments.weights).stem: arguments.weights}
    for entry in arguments.extra_weights:
        name, path = entry.split("=", 1)
        models[name] = path

    scores = pd.concat([scores_for_checkpoint(name, path, clips, conditions, arguments, scores_directory)
                        for name, path in models.items()], ignore_index=True)
    print(f"Scores faits | {timer}")

    thresholds = {}
    for name in models:
        if name == "Best_LA_model_for_DF" and "score" in manifest and manifest.score.notna().any():
            thresholds[name] = common.asvspoof_eer_threshold(manifest)
        else:
            reference = scores[(scores.modele == name) & (scores.condition == "ref")].merge(clips[["uid", "corpus", "label"]], on="uid")
            reference = reference[reference.corpus == "asv19_eval"]
            thresholds[name] = common.compute_eer_and_threshold(reference.label, reference.score)[1]

    table = effect_table(scores, clips, thresholds, arguments.n_boot, arguments.seed)
    common.write_csv(table, output_directory / "effets.csv", index=False)
    pyplot = common.setup_matplotlib()
    for name in models:
        plot_score_shifts(table, name, conditions, output_directory / f"deplacement_scores_{name}.png", pyplot)
    counts = ", ".join(f"{common.CORPUS_NAME[corpus]} {int((clips[clips.corpus == corpus].label == 1).sum())} vrais / "
                       f"{int((clips[clips.corpus == corpus].label == 0).sum())} faux"
                       for corpus in CORPUS_ORDER if corpus in set(clips.corpus))
    write_summary(arguments, table, models, conditions, counts)
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
