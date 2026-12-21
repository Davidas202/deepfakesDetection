"""Étape 6. Synthesis table: one row per measured characteristic, with a factual verdict from fixed rules.

Reads the tables of steps 3 to 5 (corpus_acoustics.py, representation_maps.py, interventions.py,
speaker_dose_probes.py) in --results and writes <results>/E6_synthese/synthese.csv and the fragment
resume/60_synthese.md. The rules below were written after reading the reports of steps 2 to 5 and before
this table was filled; they are applied as written, without adjustment.

Criteria, for a measure m (ASVspoof = the training corpus, ML-ITW = the diagnostic part):
  A  gap between corpora: in at least one class, the AUC of m between ASVspoof and ML-ITW (Q1) has a
     95 % interval that excludes 50 % and is at least 25 points away from 50 %.
  B  shortcut that does not transfer: the Q2 rule flags m "disparaît" or "s'inverse".
  C  the model uses it: an intervention that acts on m (INTERVENTIONS_OF_MEASURE) changes, on ASVspoof
     eval or on SpoofCeleb, the EER by 2 points or more, or shifts the scores of one class by at least
     1.0 more than the other (|shift of bona fide - shift of spoofs| >= 1.0).
  D  correcting it helps ML-ITW: one of those interventions lowers the EER of ML-ITW by 5 points or more
     (point estimate).
  E  linked to the residual: at l8, l24 or the AASIST output (finetune), |cos(residual, concept)| >= 0.20,
     or erasing the concept changes the EER of the ASVspoof or SpoofCeleb probe on ML-ITW by 2 points or more.
Verdict:
  explique l'écart     A and C and (B or D)
  n'explique pas       not A, or (not B and not D and not E), or (an intervention exists and not C)
  indéterminé          every other case (for example no intervention acts on m)
Speakers (4g): « nettement meilleur » = Lmax at least 5 points under L20 on ML-ITW with intervals that do
not overlap; otherwise « proche ». Dose (4h): « une petite fraction suffit » if 0.25 % reaches at least 80 %
of the gain of 2 % on ML-ITW.

Example:
  python analysis/synthesis.py --results outputs/analyse_corpus/resultats_colab/resultats
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


INTERVENTIONS_OF_MEASURE = {
    "part_silence": ["silence_1s", "vad"], "silence_debut_s": ["silence_1s", "vad"],
    "silence_fin_s": ["silence_1s", "vad"], "duree_s": [], "duree_parole_s": [],
    "rms_dbfs": ["niveau"], "crete_dbfs": ["niveau"], "facteur_crete_db": ["niveau"],
    "bp99_hz": ["bande_8k"], "part_energie_4k": ["bande_8k"],
    "coupure_haute_hz": ["aac32", "opus32", "bande_8k"], "trous_spectraux": ["aac32", "opus32"],
    "rsb_db": ["bruit_rsb20"],
}
GAP_DISTANCE = 0.25
EER_CHANGE_USED = 0.02
DIFFERENTIAL_SHIFT_USED = 1.0
EER_GAIN_MLITW = 0.05
RESIDUAL_COSINE = 0.20
ERASURE_CHANGE = 0.02
SPEAKER_GAP = 0.05
SMALL_FRACTION_SHARE = 0.80
REPRESENTATIONS = ["l8", "l24", "aasist"]



# ================================================================ criteria


def gap_criterion(q1: pd.DataFrame, measure: str) -> tuple[bool, str]:
    rows = q1[(q1.mesure == measure) & (q1.corpus_a == "asv19_train") & (q1.corpus_b == "mlitw")]
    cells, passed = [], False
    for row in rows.itertuples():
        excludes = row.auc_ic_bas > 0.5 or row.auc_ic_haut < 0.5
        passed |= bool(excludes and abs(row.auc - 0.5) >= GAP_DISTANCE)
        cells.append(f"{row.classe} {100 * row.auc:.0f}")
    return passed, ", ".join(cells)


def shortcut_criterion(q2: pd.DataFrame, measure: str) -> tuple[bool, str]:
    rows = q2[q2.mesure == measure].set_index("corpus")
    flag = rows.asv_vers_mlitw.dropna()
    flag = flag.iloc[0] if len(flag) else ""
    text = f"ASV {100 * rows.loc['asv19_train', 'auc']:.0f}, ML-ITW {100 * rows.loc['mlitw', 'auc']:.0f}"
    return flag in ("disparaît", "s'inverse"), text + (f" ({flag})" if flag else "")


def intervention_criteria(effects: pd.DataFrame, measure: str) -> tuple[bool | None, bool | None, str]:
    conditions = INTERVENTIONS_OF_MEASURE.get(measure, [])
    if not conditions:
        return None, None, "aucune"
    used, helps, cells = False, False, []
    for condition in conditions:
        rows = effects[effects.condition == condition].set_index("corpus")
        for corpus in ("asv19_eval", "scl_train"):
            row = rows.loc[corpus]
            used |= bool(abs(row.delta_eer) >= EER_CHANGE_USED
                         or abs(row.deplacement_vrai - row.deplacement_faux) >= DIFFERENTIAL_SHIFT_USED)
        helps |= bool(rows.loc["mlitw", "delta_eer"] <= -EER_GAIN_MLITW)
        cells.append(f"{condition} : ML-ITW {100 * rows.loc['mlitw', 'delta_eer']:+.1f}")
    return used, helps, "; ".join(cells)


def residual_criterion(cosines: pd.DataFrame, erasure: pd.DataFrame, measure: str) -> tuple[bool, str]:
    concept = f"mesure:{measure}"
    concept_cosines = cosines[(cosines.concept == concept) & cosines.representation.isin(REPRESENTATIONS)]
    largest_cosine = concept_cosines.cos_residu.abs().max() if len(concept_cosines) else np.nan
    changes = []
    for representation in REPRESENTATIONS:
        rows = erasure[(erasure.representation == representation) & (erasure.test == "mlitw")
                       & erasure.entrainement.isin(["asv19_train", "scl_train"])]
        reference = rows[rows.concept == "(aucun)"].set_index("entrainement").eer
        erased = rows[rows.concept == concept].set_index("entrainement").eer
        changes += list((erased - reference.reindex(erased.index)).abs().dropna())
    largest_change = max(changes) if changes else np.nan
    passed = bool((largest_cosine >= RESIDUAL_COSINE) or (largest_change >= ERASURE_CHANGE))
    return passed, f"cos abs. max {largest_cosine:.2f}, effacement max {100 * largest_change:.1f} pts"


def verdict(gap: bool, shortcut: bool, used: bool | None, helps: bool | None, residual: bool) -> str:
    if gap and used and (shortcut or helps):
        return "explique l'écart"
    if (not gap) or (not shortcut and not helps and not residual) or (used is False):
        return "n'explique pas"
    return "indéterminé"



# ================================================================ speakers and dose


def speaker_reading(transfer: pd.DataFrame) -> list[str]:
    lines = []
    for representation in ("l8", "l24"):
        rows = transfer[(transfer.representation == representation) & (transfer.test == "mlitw")].set_index("condition")
        top = rows.loc["Lmax"]
        for few in ("L20 peu de vidéos", "L20 beaucoup de vidéos"):
            low = rows.loc[few]
            clearly = (low.eer - top.eer >= SPEAKER_GAP) and (top.eer_ic_haut < low.eer_ic_bas)
            lines.append(f"| {representation} | Lmax contre {few} | {100 * top.eer:.1f} contre {100 * low.eer:.1f} | "
                         f"{'nettement meilleur' if clearly else 'proche'} |")
    return lines


def dose_reading(dose: pd.DataFrame) -> list[str]:
    lines = []
    for representation in ("l8", "l24", "aasist"):
        rows = dose[(dose.representation == representation) & (dose.test == "mlitw")].set_index("fraction").eer
        top_gain = rows.loc[0.0] - rows.loc[2.0]
        share = (rows.loc[0.0] - rows.loc[0.25]) / top_gain if top_gain > 0 else np.nan
        reading = "gain de 2 % nul ou négatif" if not np.isfinite(share) else (
            "une petite fraction suffit" if share >= SMALL_FRACTION_SHARE else "une petite fraction ne suffit pas")
        share_text = "—" if not np.isfinite(share) else f"{100 * share:.0f} %"
        lines.append(f"| {representation} | {100 * rows.loc[0.0]:.1f} | {100 * rows.loc[0.25]:.1f} | {100 * rows.loc[2.0]:.1f} | "
                     f"{share_text} | {reading} |")
    return lines



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="dossier resultats/ des étapes 2 à 5")
    arguments = parser.parse_args()
    results = Path(arguments.results)
    q1 = pd.read_csv(results / "E3_acoustique" / "q1_auc_entre_corpus.csv")
    q2 = pd.read_csv(results / "E3_acoustique" / "q2_auc_vrai_faux.csv")
    effects = pd.read_csv(results / "E5_interventions" / "effets.csv")
    effects = effects[effects.modele == "Best_LA_model_for_DF"]
    cosines = pd.read_csv(results / "E4_representations" / "finetune" / "4e_concepts_cosinus.csv")
    erasure = pd.read_csv(results / "E4_representations" / "finetune" / "4e_effacement.csv")
    transfer = pd.read_csv(results / "E4_locuteurs_dose" / "4g_transfert_locuteurs.csv")
    dose = pd.read_csv(results / "E4_locuteurs_dose" / "4h_dose.csv")

    rows = []
    for measure in INTERVENTIONS_OF_MEASURE:
        gap, gap_text = gap_criterion(q1, measure)
        shortcut, shortcut_text = shortcut_criterion(q2, measure)
        used, helps, intervention_text = intervention_criteria(effects, measure)
        residual, residual_text = residual_criterion(cosines, erasure, measure)
        rows.append({"mesure": measure, "A_ecart": gap, "B_raccourci": shortcut, "C_utilise": used, "D_aide_mlitw": helps,
                     "E_residu": residual, "verdict": verdict(gap, shortcut, used, helps, residual),
                     "q1_asv_mlitw": gap_text, "q2": shortcut_text, "interventions": intervention_text, "residu": residual_text})
    table = pd.DataFrame(rows)
    output_directory = results / "E6_synthese"
    output_directory.mkdir(exist_ok=True)
    table.to_csv(output_directory / "synthese.csv", index=False)

    def mark(value) -> str:
        return "—" if value is None else ("oui" if value else "non")

    table_lines = [f"| {row.mesure} | {row.q1_asv_mlitw} ({mark(row.A_ecart)}) | {row.q2} ({mark(row.B_raccourci)}) | "
                   f"{row.interventions} (C {mark(row.C_utilise)}, D {mark(row.D_aide_mlitw)}) | {row.residu} ({mark(row.E_residu)}) | "
                   f"**{row.verdict}** |" for row in table.itertuples()]
    rules = __doc__.split("Criteria,")[1].split("Example:")[0].rstrip()
    text = f"""
## Étape 6, synthèse

Règles écrites après la lecture des rapports des étapes 2 à 5 et avant le remplissage de ce tableau, appliquées
telles quelles (`analysis/synthesis.py`) :

```
Criteria,{rules}
```

| Mesure | Q1 ASVspoof / ML-ITW, AUC % (A) | Q2 vrai / faux, AUC % (B) | Interventions, Δ EER ML-ITW pts (C, D) | Résidu 4e (E) | Verdict |
|---|---|---|---|---|---|
{chr(10).join(table_lines)}

- `sr_natif` est exclue : tous les extraits des quatre corpus sont à 16 kHz d'origine.

### Nombre de locuteurs (4g), EER ML-ITW %

| Repr. | Comparaison | EER | Lecture |
|---|---|---|---|
{chr(10).join(speaker_reading(transfer))}

### Dose de SpoofCeleb (4h), EER ML-ITW %

| Repr. | S1 seule | 0,25 % | 2 % | Part du gain de 2 % à 0,25 % | Lecture |
|---|---|---|---|---|---|
{chr(10).join(dose_reading(dose))}
"""
    (results / "resume" / "60_synthese.md").write_text(text.strip() + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
