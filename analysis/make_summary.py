"""Assembles <out>/resume.md from the sections written by each analysis script (<out>/resume/*.md).

Example:
  python analysis/make_summary.py --limit 50
  python analysis/make_summary.py
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import common


def sha256_head(path, n=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()[:16]


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--weights", default=str(common.DEFAULT_WEIGHTS))
    a = p.parse_args()
    base = common.base_dir(a)
    parts = sorted((base / "resume").glob("*.md"))
    step0 = Path(a.out) / "etape0" / "etape0.json"
    device = json.loads(step0.read_text())["appareil"] if step0.exists() else "?"
    w = Path(a.weights)
    header = f"""# Résumé du diagnostic, XLS-R + AASIST sur ML-ITW

- Généré le {datetime.date.today().isoformat()}{f" — **ESSAI --limit {a.limit}, chiffres non interprétables**" if a.limit else ""}.
- Checkpoint `{w.name}` (sha256 des 16 premiers Mo : {sha256_head(w) if w.exists() else "absent"}), appareil {device}, graine {a.seed}.
- Prétraitement et score repris de `scripts/eval_eer.py` : 16 kHz, 64 600 échantillons (4 premières s, répétées si plus court),
  score = logit authentique, élevé = vrai.
- ML-ITW : copie Hugging Face `nccm2p2/ML-ITW`. Toutes les analyses n'utilisent que la partie diagnostic (60 % des locuteurs).
- Règle d'effectif : toute case de moins de {common.MIN_PER_CLASS} extraits dans une classe est marquée « petit effectif ».
- Aucune interprétation au-delà des chiffres.
"""
    body = "\n\n".join(f.read_text(encoding="utf-8") for f in parts)
    (base / "resume.md").write_text(header + "\n" + body, encoding="utf-8")
    print("Écrit :", base / "resume.md", f"({len(parts)} sections)")


if __name__ == "__main__":
    main()
