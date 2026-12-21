"""Assembles <out>/resume.md from the sections written by each analysis script (<out>/resume/*.md).

Example:
  python analysis/make_summary.py --limit 50
  python analysis/make_summary.py
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

import common



# SHA-256 of the first bytes of a file (16 MB by default), shortened to 16 hex characters.
def sha256_of_head(path: Path, byte_count: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        digest.update(file.read(byte_count))
    return digest.hexdigest()[:16]


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--weights", default=str(common.DEFAULT_WEIGHTS))
    parser.add_argument("--title", default="Résumé du diagnostic, XLS-R + AASIST sur ML-ITW")
    arguments = parser.parse_args()

    output_root = common.output_root(arguments)
    section_files = sorted((output_root / "resume").glob("*.md"))

    step_zero_file = Path(arguments.out) / "etape0" / "etape0.json"
    device = json.loads(step_zero_file.read_text())["appareil"] if step_zero_file.exists() else "?"

    weights_path = Path(arguments.weights)
    weights_hash = sha256_of_head(weights_path) if weights_path.exists() else "absent"
    trial_warning = f" — **ESSAI --limit {arguments.limit}, chiffres non interprétables**" if arguments.limit else ""

    header = f"""# {arguments.title}

- Généré le {datetime.date.today().isoformat()}{trial_warning}.
- Checkpoint `{weights_path.name}` (sha256 des 16 premiers Mo : {weights_hash}), appareil {device}, graine {arguments.seed}.
- Prétraitement et score repris de `scripts/eval_eer.py` : 16 kHz, 64 600 échantillons (4 premières s, répétées si plus court),
  score = logit authentique, élevé = vrai.
- ML-ITW : copie Hugging Face `nccm2p2/ML-ITW`. Toutes les analyses n'utilisent que la partie diagnostic (60 % des locuteurs).
- Règle d'effectif : toute case de moins de {common.MIN_CLIPS_PER_CLASS} extraits dans une classe est marquée « petit effectif ».
- Aucune interprétation au-delà des chiffres.
"""
    body = "\n\n".join(section_file.read_text(encoding="utf-8") for section_file in section_files)
    (output_root / "resume.md").write_text(header + "\n" + body, encoding="utf-8")
    print("Écrit :", output_root / "resume.md", f"({len(section_files)} sections)")


if __name__ == "__main__":
    main()
