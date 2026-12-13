"""Etape 9. Modele de Tak coupe apres une couche de XLS-R, avec une tete lineaire initialisee par une sonde de l'etape 8.

Le vecteur moyenne dans le temps est la representation l<couches> de extract_embeddings.py (sortie de la couche,
sans la normalisation finale de l'encodeur), donc une sonde de linear_head.py s'y branche telle quelle.

  train   entraine avec scripts/train_mirror.py (memes donnees, memes mises a jour, meme choix du checkpoint par
          quart), le modele de Tak etant remplace par le modele coupe. Options en plus de celles de train_mirror.py :
          --layers, --layerdrop, --heads-file, --head-name, --head-lr
  export  ecrit, pour linear_head.py score, des poids au format de Tak (le front-end et les couches 1 a --layers pris
          du run, le reste du modele de depart, qui n'est pas utilise par la representation) et un fichier de tetes
          qui contient la tete du run (tete lineaire seulement)
  start   ecrit le modele de depart d'un run (meme state dict que retenu.pth), pour le noter avant tout entrainement

Etape 14. --start-weights part du reseau d'un run deja fait (retenu.pth de coupe8_C2) au lieu du modele de Tak, et
--committee-heads-file / --committee-names remplacent la tete lineaire par le comite des MLP de head_ablation.py
capacity (c8_mlp_comite) : chaque MLP, sa normalisation integree a sa premiere couche, cote a cote dans une seule
tete, qui renvoie le logit de la moyenne de leurs probabilites (comme etape12_synthese.py committee). Le modele de
depart note donc exactement comme c8_mlp_comite, puis la tete est entrainee avec le reseau.

Etape 17. --keep-aasist garde tout le reste du modele de Tak au-dessus des --layers premieres couches (normalisation
finale de l'encodeur, projection LL, AASIST et couche de sortie, avec ses poids), au lieu de la tete lineaire : la case
"couches 1 a 8 + AASIST" du plan 2 x 2 (coupe8_C2 = 8 + lineaire, C2 = 24 + AASIST). Comme dans C2, tout le modele
apprend au meme taux (--lr), sans --head-lr. --layers 24 avec une sonde l24 (--heads-file, --head-name l24_scl025) donne
la case "24 couches + lineaire". load_truncated lit le nombre de couches et la presence d'AASIST dans retenu.pth.

Utilisation (MODELE_C8_MLP_TEMOIN.md). load_run(depot_de_Tak, retenu.pth) recharge le modele d'un run a partir de son
seul retenu.pth (les poids de Tak ne sont pas necessaires) ; analysis/score_audio.py note des fichiers audio avec.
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


# Head of several one-hidden-layer MLPs side by side (étape 14). Member m computes
# relu(x @ first[m].T + first_bias[m]) @ second_weight[m] + second_bias[m], its bona fide logit; the head returns the
# logit of the mean of the members' probabilities, as the committee of etape12_synthese.py (mean of probabilities).
class CommitteeHead(nn.Module):
    def __init__(self, input_size: int, members: int, hidden: int) -> None:
        super().__init__()
        self.members, self.hidden = members, hidden
        self.first = nn.Linear(input_size, members * hidden)
        self.second_weight = nn.Parameter(torch.zeros(members, hidden))
        self.second_bias = nn.Parameter(torch.zeros(members))

    # Bona fide logit of every member (batch x members)
    def member_logits(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.first(features)).view(-1, self.members, self.hidden)
        return (hidden * self.second_weight).sum(dim=-1) + self.second_bias

    # log(mean p) − log(mean (1 − p)), computed in log space so it stays finite when every member is sure
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.member_logits(features).float()
        log_count = float(np.log(self.members))
        log_bona_fide = torch.logsumexp(nn.functional.logsigmoid(logits), dim=1) - log_count
        log_spoof = torch.logsumexp(nn.functional.logsigmoid(-logits), dim=1) - log_count
        return (log_bona_fide - log_spoof)[:, None]


class TruncatedModel(nn.Module):
    def __init__(self, tak_model: nn.Module, layers: int, layerdrop: float, head: nn.Module | None = None) -> None:
        super().__init__()
        self.ssl_model = tak_model.ssl_model
        encoder = self.ssl_model.model.encoder
        encoder.layers = nn.ModuleList(list(encoder.layers)[:layers])
        encoder.layer_norm = nn.Identity()
        encoder.layerdrop = layerdrop
        self.head = head if head is not None else nn.Linear(1024, 1)

    # Time-averaged output of the last kept layer (batch x 1024), the input of the head
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssl_model.extract_feat(x.squeeze(-1)).mean(dim=1)

    # Two logits (0, bona fide logit), as Tak's model, for the weighted cross-entropy and the [:, 1] scores
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit = self.head(self.embed(x))
        return torch.cat([torch.zeros_like(logit), logit], dim=1)


# Étape 17. Tak's whole model with only the first `layers` layers of XLS-R: the final layer norm of the encoder, the LL
# projection, AASIST and the output layer are kept with their weights, so the model still returns Tak's two logits.
def truncate_tak(tak_model: nn.Module, layers: int, layerdrop: float) -> nn.Module:
    encoder = tak_model.ssl_model.model.encoder
    if layers > len(encoder.layers):
        raise SystemExit(f"--layers {layers} : XLS-R n'a que {len(encoder.layers)} couches")
    encoder.layers = nn.ModuleList(list(encoder.layers)[:layers])
    encoder.layerdrop = layerdrop
    return tak_model


# Number of XLS-R layers held by a saved state dict (keys ssl_model.model.encoder.layers.<i>.*)
def layers_in_state(state: dict[str, torch.Tensor]) -> int:
    prefix = "ssl_model.model.encoder.layers."
    indices = {int(key[len(prefix):].split(".")[0]) for key in state if key.startswith(prefix)}
    if not indices:
        raise SystemExit("Aucune couche de XLS-R dans les poids du run")
    return max(indices) + 1


# Tak's model built from his repository without loading his weights: its model.py builds XLS-R from xlsr2_300m.pt,
# read from the repository folder. A run's retenu.pth then replaces every weight that the truncated model keeps.
def build_tak_architecture(tak_repo: str) -> nn.Module:
    import os
    tak_repo = os.path.abspath(os.path.expanduser(tak_repo))
    if tak_repo not in sys.path:
        sys.path.insert(0, tak_repo)
    current_directory = os.getcwd()
    os.chdir(tak_repo)
    try:
        from model import Model
        return Model(None, "cpu")
    finally:
        os.chdir(current_directory)


# Truncated model of a run, ready for inference: Tak's repository gives the architecture (and his weights, when
# tak_weights is given, though retenu.pth replaces all of them), then the run's retenu.pth replaces the kept layers and
# the head (linear, committee or Tak's AASIST, read from the state dict). The number of layers is read from the state
# dict too (étape 17 scores runs cut at 8 and at 24 together).
def load_truncated(tak_repo: str, tak_weights: str | None, run_weights: str, layers: int | None = 8,
                   device: str = "cpu") -> nn.Module:
    state = {key.removeprefix("module."): value for key, value in torch.load(run_weights, map_location="cpu").items()}
    found = layers_in_state(state)
    if layers is not None and found != layers:
        print(f"{run_weights} : {found} couches de XLS-R dans les poids (--truncated-layers {layers} ignoré)", flush=True)
    if tak_weights is None:
        tak_model = build_tak_architecture(tak_repo)
    else:
        import eval_eer
        tak_model = eval_eer.build_model(tak_repo, tak_weights, "cpu")
    if "out_layer.weight" in state:
        model = truncate_tak(tak_model, found, 0.0)
    else:
        model = TruncatedModel(tak_model, found, 0.0, head_from_state(state))
    model.load_state_dict(state)
    return model.to(device).eval()


# A run's model from its retenu.pth alone (Tak's repository and xlsr2_300m.pt still give the architecture)
def load_run(tak_repo: str, run_weights: str, device: str = "cpu") -> nn.Module:
    return load_truncated(tak_repo, None, run_weights, None, device)


# Empty head shaped like the one of a saved state dict: a committee head when it holds head.second_weight
def head_from_state(state: dict[str, torch.Tensor]) -> nn.Module | None:
    if "head.second_weight" not in state:
        return None
    members, hidden = state["head.second_weight"].shape
    return CommitteeHead(state["head.first.weight"].shape[1], members, hidden)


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


# Members of the committee: every probe of every named head of head_ablation.py capacity (StandardScaler, then
# MLPClassifier with one ReLU hidden layer), the scaler folded into the first layer. Every head must hold the same
# number of probes, so the mean over all probes is the mean over heads of their own means (etape12_synthese.py).
def committee_members(heads_file: str, names: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    import joblib
    heads = joblib.load(heads_file)
    missing = [name for name in names if name not in heads]
    if missing:
        raise SystemExit(f"Têtes absentes de {heads_file} : {missing}")
    probe_counts = {name: len(heads[name]["probes"]) for name in names}
    if len(set(probe_counts.values())) != 1:
        raise SystemExit(f"Les têtes n'ont pas le même nombre de sondes : {probe_counts}")
    members = []
    for name in names:
        for probe in heads[name]["probes"]:
            scaler, network = probe[0], probe[-1]
            if (type(network).__name__ != "MLPClassifier" or list(network.classes_) != [0, 1] or network.activation != "relu"
                    or network.out_activation_ != "logistic" or len(network.coefs_) != 2):
                raise SystemExit(f"{name} : attendu un MLPClassifier à une couche cachée ReLU, classes [0, 1]")
            first = network.coefs_[0] / scaler.scale_[:, None]
            first_bias = network.intercepts_[0] - scaler.mean_ @ first
            members.append((first.T, first_bias, network.coefs_[1][:, 0], float(network.intercepts_[1][0])))
    hidden_sizes = {len(first_bias) for _, first_bias, _, _ in members}
    if len(hidden_sizes) != 1:
        raise SystemExit(f"Les MLP n'ont pas tous la même couche cachée : {sorted(hidden_sizes)}")
    print(f"Tête comité : {len(members)} MLP ({len(names)} têtes × {probe_counts[names[0]]} sondes), "
          f"{hidden_sizes.pop()} unités cachées chacun, logit de la moyenne de leurs probabilités", flush=True)
    return members


# Committee head holding every member of committee_members, ready to be trained with the network
def committee_head(heads_file: str, names: list[str]) -> CommitteeHead:
    members = committee_members(heads_file, names)
    head = CommitteeHead(members[0][0].shape[1], len(members), len(members[0][1]))
    with torch.no_grad():
        head.first.weight.copy_(torch.tensor(np.concatenate([first for first, _, _, _ in members]), dtype=torch.float32))
        head.first.bias.copy_(torch.tensor(np.concatenate([first_bias for _, first_bias, _, _ in members]), dtype=torch.float32))
        head.second_weight.copy_(torch.tensor(np.stack([second for _, _, second, _ in members]), dtype=torch.float32))
        head.second_bias.copy_(torch.tensor([second_bias for _, _, _, second_bias in members], dtype=torch.float32))
    return head


# Starting network of the run: Tak's model by default; with --start-weights, the kept layers of an earlier run
# (its head too, unless --committee-heads-file replaces it)
def load_start_weights(model: TruncatedModel, path: str, keep_head: bool) -> None:
    state = {key.removeprefix("module."): value for key, value in torch.load(path, map_location="cpu").items()}
    if keep_head:
        model.load_state_dict(state)
    else:
        body = {key: value for key, value in state.items() if not key.startswith("head.")}
        missing, unexpected = model.load_state_dict(body, strict=False)
        missing = [key for key in missing if not key.startswith("head.")]
        if missing or unexpected:
            raise SystemExit(f"{path} ne correspond pas au modèle coupé : manquants {missing[:3]}, en trop {unexpected[:3]}")
    print(f"Réseau de départ : {path} ({'avec' if keep_head else 'sans'} sa tête)", flush=True)


# Truncated model of a run before training: Tak's network or --start-weights, then the head (probe, committee or random),
# or, with --keep-aasist (étape 17), Tak's model cut after --layers layers with AASIST kept
def build_truncated(tak_model: nn.Module, extra: argparse.Namespace) -> nn.Module:
    if extra.keep_aasist:
        if extra.heads_file or extra.committee_heads_file or extra.start_weights:
            raise SystemExit("--keep-aasist garde la tête de Tak : pas de --heads-file, --committee-heads-file ni --start-weights")
        return truncate_tak(tak_model, extra.layers, extra.layerdrop)
    committee_names = [name for name in (extra.committee_names or "").split(",") if name]
    if extra.heads_file and extra.committee_heads_file:
        raise SystemExit("--heads-file (tête linéaire) ou --committee-heads-file (comité de MLP), pas les deux")
    if bool(extra.committee_heads_file) != bool(committee_names):
        raise SystemExit("--committee-heads-file et --committee-names vont ensemble")
    head = committee_head(extra.committee_heads_file, committee_names) if extra.committee_heads_file else None
    model = TruncatedModel(tak_model, extra.layers, extra.layerdrop, head)
    if extra.start_weights:
        load_start_weights(model, extra.start_weights, keep_head=head is None and not extra.heads_file)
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
    parser.add_argument("--keep-aasist", action="store_true",
                        help="garde AASIST et le reste du modèle de Tak au-dessus des couches gardées (étape 17)")


# Options of the starting model, shared by train and start
def add_start_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--heads-file", default=None, help="tetes.joblib de linear_head.py (défaut : tête aléatoire)")
    parser.add_argument("--head-name", default="l8_scl025")
    parser.add_argument("--start-weights", default=None,
                        help="retenu.pth d'un run du modèle coupé, réseau de départ au lieu de --init (étape 14)")
    parser.add_argument("--committee-heads-file", default=None,
                        help="tetes_capacite.joblib de head_ablation.py, tête comité de MLP (étape 14)")
    parser.add_argument("--committee-names", default=None, help="têtes du comité, séparées par des virgules")


def train(remaining: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    add_model_options(parser)
    add_start_options(parser)
    parser.add_argument("--head-lr", type=float, default=None, help="taux d'apprentissage de la tête (défaut : --lr)")
    extra, remaining = parser.parse_known_args(remaining)
    if extra.keep_aasist and extra.head_lr is not None:
        raise SystemExit("--keep-aasist : tout le modèle apprend à --lr, comme C2 (pas de --head-lr)")
    import train_mirror
    original_build = train_mirror.build_model

    def build_model(arguments: argparse.Namespace, device: str) -> nn.Module:
        model = build_truncated(original_build(arguments, device), extra).to(device)
        print(f"Modèle coupé après {extra.layers} couches de XLS-R, "
              + ("AASIST de Tak gardé (avec ses poids)" if extra.keep_aasist else "sans AASIST"), flush=True)
        return model

    train_mirror.build_model = build_model
    if not extra.keep_aasist:
        # With --keep-aasist, train_mirror's own optimizer: every parameter at --lr, as in C2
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
    state = {key.removeprefix("module."): value for key, value in torch.load(arguments.run_weights, map_location="cpu").items()}
    if head_from_state(state) is not None:
        raise SystemExit("export : tête linéaire seulement (ce run a une tête comité, notez-le avec finetune_eval.py --truncated-model)")
    model = TruncatedModel(tak_model, arguments.layers, 0.0)
    model.load_state_dict(state)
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


# Starting model of a run (Tak's weights, --start-weights, the head options), saved as retenu.pth is, so that
# finetune_eval.py score --truncated-model can score it before any update
def start(remaining: list[str]) -> None:
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    add_start_options(parser)
    parser.add_argument("--tak-repo", required=True)
    parser.add_argument("--init", required=True, help="poids de Tak (Best_LA_model_for_DF.pth), pour l'architecture")
    parser.add_argument("--out-weights", required=True)
    extra = parser.parse_args(remaining)
    import eval_eer
    model = build_truncated(eval_eer.build_model(extra.tak_repo, extra.init, "cpu"), extra)
    Path(extra.out_weights).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), extra.out_weights)
    print(f"Écrit : {extra.out_weights}")


if __name__ == "__main__":
    commands = {"train": train, "export": export, "start": start}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
