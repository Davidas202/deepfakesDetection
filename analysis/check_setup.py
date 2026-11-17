"""Step 0: sanity check and throughput.

c. EER on N bona fide + N spoof clips of ASVspoof 2019 LA eval (fixed seed); expected close to 0.15 %.
d. Device detection and throughput (clips per second, data loading included) per batch size.

Example:
  python analysis/check_setup.py --n 500
  python analysis/check_setup.py --limit 50          # quick run: 25 + 25 clips
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import common


EXPECTED_EER = 0.0015
SCORES_BETWEEN_SAVES = 200



# ================================================================ clips


def asvspoof_eval_clips(asvspoof_root: str | Path) -> pd.DataFrame:
    protocol_path = Path(asvspoof_root) / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
    clip_rows = []
    with open(protocol_path) as protocol_file:
        for line in protocol_file:
            _, utterance, _, attack, key = line.split()
            audio_path = str(Path(asvspoof_root) / "ASVspoof2019_LA_eval" / "flac" / f"{utterance}.flac")
            clip_rows.append((utterance, audio_path, 1 if key == "bonafide" else 0, attack))
    return pd.DataFrame(clip_rows, columns=["utt", "path", "label", "attack"])



# ================================================================ c. sanity check


# Scores the sample, cached per clip in cache_path so an interrupted run resumes.
def score_sample(
    sample: pd.DataFrame,
    model: torch.nn.Module,
    device: str,
    cache_path: Path,
    arguments: argparse.Namespace,
) -> pd.DataFrame:
    if cache_path.exists():
        cached_scores = pd.read_csv(cache_path)
    else:
        cached_scores = pd.DataFrame(columns=["utt", "score"])
    clips_to_score = sample[~sample.utt.isin(cached_scores.utt)]
    print(f"Test de bon sens : {len(sample)} extraits, {len(clips_to_score)} à calculer")

    loader = common.make_audio_loader(clips_to_score.path.tolist(), arguments.batch, arguments.workers)
    new_scores: list[tuple[str, float]] = []
    with torch.no_grad():
        for waveforms, row_positions in tqdm(loader):
            batch_scores = model(waveforms.to(device))[:, 1].float().cpu().numpy().ravel()
            batch_utterances = clips_to_score.utt.iloc[row_positions.numpy()].tolist()
            new_scores += list(zip(batch_utterances, batch_scores.tolist()))

            if len(new_scores) >= SCORES_BETWEEN_SAVES:
                cached_scores = pd.concat([cached_scores, pd.DataFrame(new_scores, columns=["utt", "score"])])
                common.write_csv(cached_scores, cache_path, index=False)
                new_scores = []

    cached_scores = pd.concat([cached_scores, pd.DataFrame(new_scores, columns=["utt", "score"])])
    common.write_csv(cached_scores, cache_path, index=False)
    return sample.merge(cached_scores, on="utt")



# ================================================================ d. throughput


# Clips per second for each batch size, data loading included;
# the first batches (worker start-up) are not timed.
def measure_throughput(
    audio_paths: list[str],
    model: torch.nn.Module,
    device: str,
    batch_sizes: list[int],
    arguments: argparse.Namespace,
) -> pd.DataFrame:
    throughput_rows = []
    warmup_batches = max(1, arguments.workers)

    for batch_size in batch_sizes:
        clip_count = max(arguments.throughput_clips, 4 * batch_size * warmup_batches)
        clips = (audio_paths * 4)[:clip_count]
        batch_iterator = iter(common.make_audio_loader(clips, batch_size, arguments.workers))

        with torch.no_grad():
            for _ in range(warmup_batches):
                waveforms, _ = next(batch_iterator)
                model(waveforms.to(device))[:, 1].cpu()

            start_time, timed_clips = time.time(), 0
            for waveforms, _ in batch_iterator:
                model(waveforms.to(device))[:, 1].cpu()
                timed_clips += len(waveforms)

        clips_per_second = timed_clips / (time.time() - start_time) if timed_clips else np.nan
        throughput_rows.append({"batch": batch_size, "extraits_par_s": clips_per_second})
        print(f"Lot {batch_size:>2} : {clips_per_second:.1f} extraits/s ({timed_clips} extraits chronométrés)")

    return pd.DataFrame(throughput_rows)



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), with_model_options=True)
    parser.add_argument("--asv-root", default=str(common.DEFAULT_ASVSPOOF_ROOT))
    parser.add_argument("--n", type=int, default=500, help="extraits par classe")
    parser.add_argument("--batches", default="1,4,8,16", help="tailles de lot pour le débit")
    parser.add_argument("--throughput-clips", type=int, default=64, help="extraits par mesure de débit")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    clips_per_class = arguments.limit // 2 if arguments.limit else arguments.n
    output_directory = common.output_subdirectory(arguments, "etape0")

    eval_clips = asvspoof_eval_clips(arguments.asv_root)
    sample = pd.concat([class_clips.sample(clips_per_class, random_state=arguments.seed)
                        for _, class_clips in eval_clips.groupby("label")])
    sample = sample.sort_values("utt").reset_index(drop=True)

    model, device = common.load_model(arguments)
    print("Appareil :", device, "|", torch.__version__)

    # ---- c. sanity check
    scored_sample = score_sample(sample, model, device,
                                 output_directory / f"bon_sens_scores_n{clips_per_class}.csv", arguments)
    equal_error_rate, eer_threshold = common.compute_eer_and_threshold(scored_sample.label, scored_sample.score)
    area_under_curve = common.compute_auc(scored_sample.label, scored_sample.score)
    mean_bona_fide_score = scored_sample[scored_sample.label == 1].score.mean()
    mean_spoof_score = scored_sample[scored_sample.label == 0].score.mean()
    print(f"EER {100 * equal_error_rate:.2f} % | AUC {100 * area_under_curve:.2f} | seuil {eer_threshold:.3f} "
          f"| moyenne vrais {mean_bona_fide_score:.2f}, faux {mean_spoof_score:.2f}")

    # ---- d. throughput
    batch_sizes = [int(value) for value in arguments.batches.split(",")]
    throughput = measure_throughput(sample.path.tolist(), model, device, batch_sizes, arguments)
    common.write_csv(throughput, output_directory / "debit.csv", index=False)

    # ---- summary
    summary = {
        "appareil": device, "torch": torch.__version__, "n_par_classe": clips_per_class,
        "eer": equal_error_rate, "auc": area_under_curve, "seuil_eer": eer_threshold, "eer_attendu": EXPECTED_EER,
        "debit_max_extraits_par_s": float(throughput.extraits_par_s.max()),
        "meilleur_lot": int(throughput.loc[throughput.extraits_par_s.idxmax(), "batch"]),
    }
    common.save_json(summary, output_directory / "etape0.json")

    conformity = "Conforme." if equal_error_rate < 0.01 else "**Non conforme, à vérifier.**"
    common.write_summary_fragment(arguments, "00_etape0", f"""
## Étape 0, test de bon sens et débit

- Hypothèse visée : aucune (vérification du chargement, du prétraitement et du sens du score).
- ASVspoof 2019 LA eval, {clips_per_class} vrais + {clips_per_class} faux tirés au hasard (graine {arguments.seed}).
- EER {common.format_percent(equal_error_rate)} % (attendu ≈ 0,15 %), AUC {common.format_percent(area_under_curve)} %. {conformity}
- Avec {clips_per_class} extraits par classe, la résolution de l'EER est d'environ {100 / clips_per_class:.2f} point ; aucun intervalle n'est calculé ici.
- Appareil {device}, débit maximal {summary['debit_max_extraits_par_s']:.1f} extraits/s (lot {summary['meilleur_lot']}, chargement audio compris).
""")
    print("Écrit :", output_directory)


if __name__ == "__main__":
    main()
