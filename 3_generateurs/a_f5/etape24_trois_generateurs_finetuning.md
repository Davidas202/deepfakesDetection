## Étape 24 : clones de trois générateurs et augmentations de David pendant le fine-tuning

- Extraits, ML-ITW 13287 vrais et 3763 faux / 110 locuteurs, ML-ITW anglais 4392 vrais et 1133 faux / 36 locuteurs, ML-ITW autres langues 8895 vrais et 2630 faux / 82 locuteurs, In-the-Wild 6282 vrais et 3718 faux / 54 locuteurs, ASVspoof eval 516 vrais et 4484 faux / 67 locuteurs, SpoofCeleb eval 500 vrais et 4500 faux / 40 locuteurs. ML-ITW, partie diagnostic seulement.
- Les runs partent de c8_mlp_comite et refont la recette de c8_mlp_temoin (C2, 6 376 mises à jour, graine 1234, RawBoost algo 3). c8_mlp_gen3 ajoute les clones F5, XTTS-v2 et Seed-VC des vraies voix de C2 (un par vraie voix et par générateur, niveau ramené à celui de la vraie voix) ; c8_mlp_gen3_david ajoute en plus les augmentations de David après RawBoost.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), appariés entre modèles.
- Écart entre graines |coupe8_C2_s2 − coupe8_C2| sur ML-ITW : 1.4 point.
- Runs
  - `c8_mlp_gen3`, RawBoost algo 3, augmentation aucune, graine 1234, Tesla T4. EER de sélection (%) q1 0.46, q2 0.60, q3 0.99, q4 0.70, quart retenu 1. Fichiers vus {'spoofceleb_spoof': 46337, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4671, 'asvspoof_bonafide': 2591}.
  - `c8_mlp_gen3_david`, RawBoost algo 3, augmentation bruits p 0.5 (0.0-20.0 dB), réverbération p 0.3, codec p 0.3, graine 1234, Tesla T4. EER de sélection (%) q1 0.72, q2 0.83, q3 1.09, q4 0.62, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46337, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4671, 'asvspoof_bonafide': 2591}.
  - `c8_mlp_temoin`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 0.59, q2 0.62, q3 0.36, q4 0.37, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
  - `c8_mlp_f5c2x10`, RawBoost algo 3, augmentation aucune, graine 1234, Tesla T4. EER de sélection (%) q1 1.89, q2 1.58, q3 1.45, q4 1.24, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46367, 'asvspoof_spoof': 22914, 'spoofceleb_bonafide': 4641, 'asvspoof_bonafide': 2590}.

### Verdicts (règles fixées avant les résultats, ML-ITW diagnostic)

- **Q1, clones de trois générateurs**, c8_mlp_gen3 − c8_mlp_temoin : -0.1 [-2.2 ; 1.5] point → **pas d'effet net au-delà du bruit de graine**.
- **Q2, augmentations de David par-dessus RawBoost**, c8_mlp_gen3_david − c8_mlp_gen3 : +4.6 [1.6 ; 8.0] point → **nuit**.

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c8_mlp_gen3 | 21.7 [16.7 ; 27.4] | 20.0 [13.7 ; 26.8] | 22.1 [16.1 ; 31.1] | 5.0 [3.3 ; 6.9] | 0.2 [0.0 ; 0.6] | 1.4 [0.8 ; 1.7] |
| c8_mlp_gen3_david | 26.3 [20.4 ; 33.3] | 29.9 [18.4 ; 43.5] | 23.4 [16.9 ; 32.6] | 5.7 [3.5 ; 8.0] | 0.4 [0.0 ; 0.8] | 1.5 [1.0 ; 2.5] |
| c8_mlp_temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] | 5.1 [3.2 ; 7.4] | 0.4 [0.2 ; 0.8] | 1.1 [0.7 ; 1.8] |
| c8_mlp_f5c2x10 | 21.4 [16.1 ; 27.6] | 20.8 [13.6 ; 29.0] | 21.2 [15.3 ; 30.4] | 5.8 [3.9 ; 8.1] | 0.6 [0.2 ; 0.9] | 1.6 [1.0 ; 2.1] |
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.6 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |

### Différences appariées (points d'EER, négatif = le premier modèle fait mieux)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c8_mlp_gen3 − c8_mlp_temoin | -0.1 [-2.2 ; 1.5] | -0.8 [-4.2 ; 2.2] | -0.3 [-2.2 ; 1.9] | -0.1 [-1.4 ; 1.3] | -0.2 [-0.6 ; 0.0] | +0.2 [-0.4 ; 0.6] |
| c8_mlp_gen3_david − c8_mlp_gen3 | +4.6 [1.6 ; 8.0] | +10.0 [2.7 ; 18.5] | +1.3 [-0.7 ; 4.2] | +0.6 [-0.6 ; 2.0] | +0.3 [-0.2 ; 0.4] | +0.1 [-0.4 ; 1.2] |
| c8_mlp_gen3 − c8_mlp_f5c2x10 | +0.3 [-1.7 ; 2.0] | -0.8 [-5.5 ; 3.8] | +0.9 [-0.9 ; 2.4] | -0.8 [-1.8 ; 0.3] | -0.4 [-0.6 ; 0.0] | -0.3 [-0.8 ; 0.4] |
| c8_mlp_gen3_david − c8_mlp_temoin | +4.5 [0.9 ; 8.3] | +9.2 [-0.2 ; 18.5] | +1.0 [-1.4 ; 4.2] | +0.5 [-1.2 ; 2.5] | +0.1 [-0.5 ; 0.2] | +0.4 [-0.4 ; 1.4] |
| coupe8_C2_s2 − coupe8_C2 | -1.4 [-2.6 ; -0.5] | -2.9 [-5.5 ; 0.4] | -0.9 [-1.9 ; -0.0] | -0.4 [-1.1 ; 0.4] | -0.3 [-1.1 ; 0.0] | +0.6 [-0.1 ; 0.8] |

- c8_mlp_gen3 − c8_mlp_f5c2x10 compare trois générateurs à F5 seul à dose de clones proche ; le niveau des clones n'est normalisé que dans c8_mlp_gen3. Sans verdict.
- Tableaux : `E24_generateurs_ft/eer.csv`, `differences.csv`.
