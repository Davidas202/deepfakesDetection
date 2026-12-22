## Étape 6, synthèse

Règles écrites après la lecture des rapports des étapes 2 à 5 et avant le remplissage de ce tableau, appliquées
telles quelles (`analysis/synthesis.py`) :

```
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
```

| Mesure | Q1 ASVspoof / ML-ITW, AUC % (A) | Q2 vrai / faux, AUC % (B) | Interventions, Δ EER ML-ITW pts (C, D) | Résidu 4e (E) | Verdict |
|---|---|---|---|---|---|
| part_silence | vrai 100, faux 99 (oui) | ASV 70, ML-ITW 57 (disparaît) (oui) | silence_1s : ML-ITW +0.1; vad : ML-ITW +2.9 (C oui, D non) | cos abs. max 0.27, effacement max 0.4 pts (oui) | **explique l'écart** |
| silence_debut_s | vrai 99, faux 97 (oui) | ASV 69, ML-ITW 57 (disparaît) (oui) | silence_1s : ML-ITW +0.1; vad : ML-ITW +2.9 (C oui, D non) | cos abs. max 0.20, effacement max 0.5 pts (non) | **explique l'écart** |
| silence_fin_s | vrai 95, faux 93 (oui) | ASV 49, ML-ITW 50 (non) | silence_1s : ML-ITW +0.1; vad : ML-ITW +2.9 (C oui, D non) | cos abs. max 0.18, effacement max 0.1 pts (non) | **n'explique pas** |
| duree_s | vrai 43, faux 41 (non) | ASV 52, ML-ITW 51 (non) | aucune (C —, D —) | cos abs. max 0.14, effacement max 0.1 pts (non) | **n'explique pas** |
| duree_parole_s | vrai 13, faux 20 (oui) | ASV 44, ML-ITW 51 (disparaît) (oui) | aucune (C —, D —) | cos abs. max 0.18, effacement max 0.4 pts (non) | **indéterminé** |
| rms_dbfs | vrai 82, faux 51 (oui) | ASV 45, ML-ITW 23 (non) | niveau : ML-ITW -6.3 (C oui, D oui) | cos abs. max 0.45, effacement max 0.1 pts (oui) | **explique l'écart** |
| crete_dbfs | vrai 97, faux 90 (oui) | ASV 52, ML-ITW 26 (non) | niveau : ML-ITW -6.3 (C oui, D oui) | cos abs. max 0.43, effacement max 0.3 pts (oui) | **explique l'écart** |
| facteur_crete_db | vrai 76, faux 85 (oui) | ASV 55, ML-ITW 70 (non) | niveau : ML-ITW -6.3 (C oui, D oui) | cos abs. max 0.22, effacement max 0.9 pts (oui) | **explique l'écart** |
| bp99_hz | vrai 48, faux 41 (non) | ASV 55, ML-ITW 47 (non) | bande_8k : ML-ITW +1.5 (C non, D non) | cos abs. max 0.06, effacement max 0.1 pts (non) | **n'explique pas** |
| part_energie_4k | vrai 47, faux 40 (non) | ASV 55, ML-ITW 48 (non) | bande_8k : ML-ITW +1.5 (C non, D non) | cos abs. max 0.08, effacement max 0.3 pts (non) | **n'explique pas** |
| coupure_haute_hz | vrai 51, faux 29 (non) | ASV 75, ML-ITW 52 (disparaît) (oui) | aac32 : ML-ITW -1.8; opus32 : ML-ITW -0.8; bande_8k : ML-ITW +1.5 (C oui, D non) | cos abs. max 0.03, effacement max 0.5 pts (non) | **n'explique pas** |
| trous_spectraux | vrai 82, faux 76 (oui) | ASV 31, ML-ITW 31 (non) | aac32 : ML-ITW -1.8; opus32 : ML-ITW -0.8 (C oui, D non) | cos abs. max 0.35, effacement max 1.3 pts (oui) | **indéterminé** |
| rsb_db | vrai 100, faux 96 (oui) | ASV 48, ML-ITW 60 (non) | bruit_rsb20 : ML-ITW +4.0 (C non, D non) | cos abs. max 0.22, effacement max 0.4 pts (oui) | **n'explique pas** |

- `sr_natif` est exclue : tous les extraits des quatre corpus sont à 16 kHz d'origine.

### Nombre de locuteurs (4g), EER ML-ITW %

| Repr. | Comparaison | EER | Lecture |
|---|---|---|---|
| l8 | Lmax contre L20 peu de vidéos | 26.9 contre 28.3 | proche |
| l8 | Lmax contre L20 beaucoup de vidéos | 26.9 contre 30.9 | proche |
| l24 | Lmax contre L20 peu de vidéos | 26.3 contre 27.4 | proche |
| l24 | Lmax contre L20 beaucoup de vidéos | 26.3 contre 30.3 | proche |

### Dose de SpoofCeleb (4h), EER ML-ITW %

| Repr. | S1 seule | 0,25 % | 2 % | Part du gain de 2 % à 0,25 % | Lecture |
|---|---|---|---|---|---|
| l8 | 40.8 | 26.8 | 28.7 | 116 % | une petite fraction suffit |
| l24 | 44.5 | 25.7 | 28.9 | 121 % | une petite fraction suffit |
| aasist | 43.3 | 48.4 | 47.7 | — | gain de 2 % nul ou négatif |
