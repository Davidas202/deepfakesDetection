"""Silence at the start and end of the clips, one measure for the four corpora.

Reads the per-clip measures of the corpus analysis (E3_acoustique/mesures_par_extrait.parquet,
written by corpus_acoustics.py with the rule of acoustic_inventory.py: 25 ms frames, 10 ms hop,
a frame is silent when it is more than 35 dB below the loudest frame of the clip) and writes

  1_understanding_mlitw/a_baseline_ice/03_silences_par_corpus.md summary tables (French)
  <output>/silences_par_corpus.csv           per corpus and class
  <output>/silences_asvspoof_par_attaque.csv ASVspoof 2019 LA train, per attack

Usage:
  python analysis/silences_corpus.py \
      --measures outputs/analyse_corpus/resultats_colab/resultats/E3_acoustique/mesures_par_extrait.parquet \
      --output outputs/analyse_corpus/resultats_colab/resultats/E3_acoustique
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CORPUS_ORDER = ["asv19_train", "scl_train", "itw", "mlitw"]
CORPUS_NAME = {"asv19_train": "ASVspoof 2019 LA (train)", "scl_train": "SpoofCeleb (train)",
               "itw": "In-the-Wild", "mlitw": "ML-ITW (diagnostic)"}
LONG_SILENCE_S = 0.5


def describe(group: pd.DataFrame) -> pd.Series:
    start, end = group.silence_debut_s, group.silence_fin_s
    return pd.Series({
        "extraits": len(group),
        "locuteurs": group.groupe_locuteur.nunique(),
        "debut_moyenne_s": start.mean(),
        "debut_mediane_s": start.median(),
        "debut_q1_s": start.quantile(0.25),
        "debut_q3_s": start.quantile(0.75),
        "debut_plus_de_0_5_s_pct": 100 * (start > LONG_SILENCE_S).mean(),
        "fin_moyenne_s": end.mean(),
        "fin_mediane_s": end.median(),
    })


def number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def table_lines(table: pd.DataFrame, first_columns: list[str]) -> list[str]:
    header = first_columns + ["Extraits", "Moy. (s)", "Méd. (s)", "Q1 à Q3 (s)", "> 0,5 s", "Fin, moy. (s)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for keys, row in table.iterrows():
        keys = keys if isinstance(keys, tuple) else (keys,)
        lines.append("| " + " | ".join(list(keys) + [
            f"{int(row.extraits)}", number(row.debut_moyenne_s), number(row.debut_mediane_s),
            f"{number(row.debut_q1_s)} à {number(row.debut_q3_s)}",
            f"{number(row.debut_plus_de_0_5_s_pct, 1)} %", number(row.fin_moyenne_s)]) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=Path("1_understanding_mlitw/a_baseline_ice/03_silences_par_corpus.md"))
    arguments = parser.parse_args()

    clips = pd.read_parquet(arguments.measures)
    clips = clips[clips.role == "analyse"]

    by_corpus = clips.groupby(["corpus", "label"]).apply(describe)
    by_attack = clips[clips.corpus == "asv19_train"].groupby("attack").apply(describe)
    arguments.output.mkdir(parents=True, exist_ok=True)
    by_corpus.to_csv(arguments.output / "silences_par_corpus.csv")
    by_attack.to_csv(arguments.output / "silences_asvspoof_par_attaque.csv")

    corpus_rows = []
    for corpus in CORPUS_ORDER:
        for label, name in [(1, "vrais"), (0, "faux")]:
            row = by_corpus.loc[(corpus, label)]
            corpus_rows.append(((CORPUS_NAME[corpus], name), row))
    corpus_table = pd.DataFrame([row for _, row in corpus_rows],
                                index=pd.MultiIndex.from_tuples([keys for keys, _ in corpus_rows]))
    attack_table = by_attack.rename(index={"bonafide": "vrais"})

    real = by_corpus.loc[("asv19_train", 1)]
    fake = by_corpus.loc[("asv19_train", 0)]
    attacks = by_attack.drop(index="bonafide")
    lowest, highest = attacks.debut_moyenne_s.idxmin(), attacks.debut_moyenne_s.idxmax()
    summary = [
        "# Silences des corpus, une seule mesure",
        "",
        f"Calculé par `analysis/silences_corpus.py` à partir de `{arguments.measures.name}` (analyse des corpus, étape 3).",
        "",
        "- Mesure de `analysis/acoustic_inventory.py` : audio à 16 kHz, trames de 25 ms (pas de 10 ms), une trame est",
        "  du silence si son énergie est à plus de 35 dB sous la trame la plus forte de l'extrait. Silence de début =",
        "  temps avant la première trame de parole ; silence de fin = temps après la dernière.",
        "- Échantillon : tous les vrais d'ASVspoof 2019 LA train, 500 faux par attaque, et 3 000 vrais et 3 000 faux",
        "  pour chacun des trois autres corpus (ML-ITW : partie diagnostic seulement).",
        "- Ces chiffres diffèrent de ceux de 1_understanding_mlitw/a_baseline_ice/paires_miroir_sans_silences.md, mesurés avec Silero VAD (autre méthode) :",
        "  ne pas mélanger les deux.",
        "",
        "## Silence au début de l'extrait, par corpus et par classe",
        "",
        *table_lines(corpus_table, ["Corpus", "Classe"]),
        "",
        "« > 0,5 s » : part des extraits qui commencent par plus d'une demi-seconde de silence.",
        "",
        "## ASVspoof 2019 LA train, par attaque",
        "",
        *table_lines(attack_table, ["Attaque"]),
        "",
        "## En bref",
        "",
        f"- Vrais d'ASVspoof train : {number(real.debut_moyenne_s)} s de silence au début en moyenne, "
        f"{number(real.debut_plus_de_0_5_s_pct, 0)} % au-dessus de 0,5 s.",
        f"- Faux d'ASVspoof train : {number(fake.debut_moyenne_s)} s en moyenne, de "
        f"{number(attacks.debut_moyenne_s.min())} s ({lowest}) à {number(attacks.debut_moyenne_s.max())} s ({highest}) selon l'attaque.",
        "- SpoofCeleb et ML-ITW : presque aucun silence au début, vrais comme faux.",
        "",
    ]
    arguments.summary.write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
