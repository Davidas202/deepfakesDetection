"""Etape 9. Modele de Tak coupe apres une couche de XLS-R, avec une tete lineaire initialisee par une sonde de l'etape 8.

Le vecteur moyenne dans le temps est la representation l<couches> de extract_embeddings.py (sortie de la couche,
sans la normalisation finale de l'encodeur), donc une sonde de linear_head.py s'y branche telle quelle.

  train   entraine avec scripts/train_mirror.py (memes donnees, memes mises a jour, meme choix du checkpoint par
          quart), le modele de Tak etant remplace par le modele coupe. Options en plus de celles de train_mirror.py :
          --layers, --layerdrop, --heads-file, --head-name, --head-lr
  export  ecrit, pour linear_head.py score, des poids au format de Tak (le front-end et les couches 1 a --layers pris
          du run, le reste du modele de depart, qui n'est pas utilise par la representation) et un fichier de tetes
          qui contient la tete du run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))
sys.path.insert(0, str(REPOSITORY / "analysis"))


class TruncatedModel(nn.Module):
    def __init__(self, tak_model: nn.Module, layers: int, layerdrop: float) -> None:
        super().__init__()
        self.ssl_model = tak_model.ssl_model
        encoder = self.ssl_model.model.encoder
        encoder.layers = nn.ModuleList(list(encoder.layers)[:layers])
        encoder.layer_norm = nn.Identity()
        encoder.layerdrop = layerdrop
        self.head = nn.Linear(1024, 1)

    # Time-averaged output of the last kept layer (batch x 1024), the input of the head
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssl_model.extract_feat(x.squeeze(-1)).mean(dim=1)

    # Two logits (0, bona fide logit), as Tak's model, for the weighted cross-entropy and the [:, 1] scores
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit = self.head(self.embed(x))
        return torch.cat([torch.zeros_like(logit), logit], dim=1)


# Truncated model of a run, ready for inference: Tak's repository and weights give the architecture,
# then the run's retenu.pth replaces the kept layers and the head
def load_truncated(tak_repo: str, tak_weights: str, run_weights: str, layers: int = 8, device: str = "cpu") -> TruncatedModel:
    import eval_eer
    model = TruncatedModel(eval_eer.build_model(tak_repo, tak_weights, "cpu"), layers, 0.0)
    state = torch.load(run_weights, map_location="cpu")
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    return model.to(device).eval()


# Bona fide logit of a head of linear_head.py on the raw representation: the StandardScaler folded into the weights,
# the probes of the head averaged (average of their logits)
def probe_weights(heads_file: str, name: str) -> tuple[np.ndarray, float]:
    import joblib
    head = joblib.load(heads_file)[name]
    weights, biases = [], []
    for probe in head["probes"]:
        scaler, regression = probe[0], probe[-1]
        if list(regression.classes_) != [0, 1]:
            raise SystemExit(f"Classes inattendues dans {name} : {regression.classes_}")
        coefficient = regression.coef_[0] / scaler.scale_
        weights.append(coefficient)
        biases.append(regression.intercept_[0] - float(coefficient @ scaler.mean_))
    print(f"Tête initialisée par {name} ({len(weights)} sonde(s), représentation {head['representation']})", flush=True)
    return np.mean(weights, axis=0), float(np.mean(biases))


def build_truncated(tak_model: nn.Module, extra: argparse.Namespace) -> TruncatedModel:
    model = TruncatedModel(tak_model, extra.layers, extra.layerdrop)
    if extra.heads_file:
        weight, bias = probe_weights(extra.heads_file, extra.head_name)
        with torch.no_grad():
            model.head.weight.copy_(torch.tensor(weight, dtype=torch.float32)[None])
            model.head.bias.fill_(bias)
    return model


def make_optimizer(model: nn.Module, arguments: argparse.Namespace, extra: argparse.Namespace):
    body = [parameter for name, parameter in model.named_parameters() if parameter.requires_grad and not name.startswith("head.")]
    head = [parameter for parameter in model.head.parameters() if parameter.requires_grad]
    groups = [{"params": body, "lr": arguments.lr}, {"params": head, "lr": extra.head_lr or arguments.lr}]
    print(f"Optimiseur : {sum(p.numel() for p in body):,} paramètres à lr {arguments.lr:g}, "
          f"tête à lr {extra.head_lr or arguments.lr:g}", flush=True)
    if arguments.adam_8bit:
        import bitsandbytes
        return bitsandbytes.optim.Adam8bit(groups, lr=arguments.lr, weight_decay=arguments.weight_decay)
    return torch.optim.Adam(groups, lr=arguments.lr, weight_decay=arguments.weight_decay)


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--layers", type=int, default=8, help="couches de XLS-R gardées")
    parser.add_argument("--layerdrop", type=float, default=0.0, help="layerdrop des couches gardées (XLS-R : 0.1)")


def train(remaining: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    add_model_options(parser)
    parser.add_argument("--heads-file", default=None, help="tetes.joblib de linear_head.py (défaut : tête aléatoire)")
    parser.add_argument("--head-name", default="l8_scl025")
    parser.add_argument("--head-lr", type=float, default=None, help="taux d'apprentissage de la tête (défaut : --lr)")
    extra, remaining = parser.parse_known_args(remaining)
    import train_mirror
    original_build = train_mirror.build_model

    def build_model(arguments: argparse.Namespace, device: str) -> nn.Module:
        model = build_truncated(original_build(arguments, device), extra).to(device)
        print(f"Modèle coupé après {extra.layers} couches de XLS-R, sans AASIST", flush=True)
        return model

    train_mirror.build_model = build_model
    train_mirror.make_optimizer = lambda model, arguments: make_optimizer(model, arguments, extra)
    sys.argv = [str(REPOSITORY / "scripts" / "train_mirror.py")] + remaining
    train_mirror.main()


def export(remaining: list[str]) -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    parser.add_argument("--tak-repo", required=True)
    parser.add_argument("--init", required=True, help="poids de départ du run (Best_LA_model_for_DF.pth)")
    parser.add_argument("--run-weights", required=True, help="retenu.pth du run")
    parser.add_argument("--name", required=True, help="nom de la tête (scores dans lin_<nom>)")
    parser.add_argument("--out-weights", required=True)
    parser.add_argument("--out-heads", required=True)
    arguments = parser.parse_args(remaining)
    import eval_eer
    tak_model = eval_eer.build_model(arguments.tak_repo, arguments.init, "cpu")
    merged = {key: value.clone() for key, value in tak_model.state_dict().items()}
    model = TruncatedModel(tak_model, arguments.layers, 0.0)
    state = torch.load(arguments.run_weights, map_location="cpu")
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    replaced = 0
    for key, value in model.ssl_model.state_dict().items():
        merged[f"ssl_model.{key}"] = value
        replaced += 1
    Path(arguments.out_weights).parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, arguments.out_weights)
    weight = model.head.weight.detach().double().numpy()[0]
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_, scaler.var_ = np.zeros(len(weight)), np.ones(len(weight)), np.ones(len(weight))
    scaler.n_features_in_, scaler.n_samples_seen_ = len(weight), 1
    regression = LogisticRegression()
    regression.classes_, regression.coef_ = np.array([0, 1]), weight[None]
    regression.intercept_, regression.n_features_in_, regression.n_iter_ = np.array([float(model.head.bias)]), len(weight), np.array([0])
    heads = {arguments.name: {"representation": f"l{arguments.layers}", "probes": [make_pipeline(scaler, regression)]}}
    Path(arguments.out_heads).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(heads, arguments.out_heads)
    print(f"Écrit : {arguments.out_weights} ({replaced} tenseurs du run) et {arguments.out_heads} (tête {arguments.name})")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "export"):
        raise SystemExit(__doc__)
    {"train": train, "export": export}[sys.argv[1]](sys.argv[2:])
