# Silences des corpus, une seule mesure

Calculé par `analysis/silences_corpus.py` à partir de `mesures_par_extrait.parquet` (analyse des corpus, étape 3).

- Mesure de `analysis/acoustic_inventory.py` : audio à 16 kHz, trames de 25 ms (pas de 10 ms), une trame est
  du silence si son énergie est à plus de 35 dB sous la trame la plus forte de l'extrait. Silence de début =
  temps avant la première trame de parole ; silence de fin = temps après la dernière.
- Échantillon : tous les vrais d'ASVspoof 2019 LA train, 500 faux par attaque, et 3 000 vrais et 3 000 faux
  pour chacun des trois autres corpus (ML-ITW : partie diagnostic seulement).
- Ces chiffres diffèrent de ceux de resultats/explorations/paires_miroir_sans_silences.md, mesurés avec Silero VAD (autre méthode) :
  ne pas mélanger les deux.

## Silence au début de l'extrait, par corpus et par classe

| Corpus | Classe | Extraits | Moy. (s) | Méd. (s) | Q1 à Q3 (s) | > 0,5 s | Fin, moy. (s) |
|---|---|---|---|---|---|---|---|
| ASVspoof 2019 LA (train) | vrais | 2580 | 0,92 | 0,88 | 0,67 à 1,13 | 89,6 % | 0,40 |
| ASVspoof 2019 LA (train) | faux | 3000 | 0,60 | 0,39 | 0,12 à 1,05 | 42,5 % | 0,38 |
| SpoofCeleb (train) | vrais | 3000 | 0,00 | 0,00 | 0,00 à 0,00 | 0,0 % | 0,00 |
| SpoofCeleb (train) | faux | 3000 | 0,01 | 0,00 | 0,00 à 0,00 | 0,0 % | 0,00 |
| In-the-Wild | vrais | 3000 | 0,15 | 0,04 | 0,00 à 0,33 | 0,4 % | 0,12 |
| In-the-Wild | faux | 3000 | 0,22 | 0,24 | 0,19 à 0,28 | 0,6 % | 0,19 |
| ML-ITW (diagnostic) | vrais | 3000 | 0,01 | 0,00 | 0,00 à 0,02 | 0,0 % | 0,03 |
| ML-ITW (diagnostic) | faux | 3000 | 0,01 | 0,00 | 0,00 à 0,02 | 0,0 % | 0,04 |

« > 0,5 s » : part des extraits qui commencent par plus d'une demi-seconde de silence.

## ASVspoof 2019 LA train, par attaque

| Attaque | Extraits | Moy. (s) | Méd. (s) | Q1 à Q3 (s) | > 0,5 s | Fin, moy. (s) |
|---|---|---|---|---|---|---|
| A01 | 500 | 0,13 | 0,11 | 0,07 à 0,21 | 0,0 % | 0,08 |
| A02 | 500 | 1,11 | 1,12 | 1,04 à 1,17 | 100,0 % | 0,49 |
| A03 | 500 | 0,37 | 0,36 | 0,34 à 0,39 | 0,0 % | 0,29 |
| A04 | 500 | 0,06 | 0,05 | 0,03 à 0,09 | 0,0 % | 0,39 |
| A05 | 500 | 1,01 | 1,00 | 0,67 à 1,34 | 80,0 % | 0,58 |
| A06 | 500 | 0,89 | 0,90 | 0,50 à 1,19 | 74,8 % | 0,45 |
| vrais | 2580 | 0,92 | 0,88 | 0,67 à 1,13 | 89,6 % | 0,40 |

## En bref

- Vrais d'ASVspoof train : 0,92 s de silence au début en moyenne, 90 % au-dessus de 0,5 s.
- Faux d'ASVspoof train : 0,60 s en moyenne, de 0,06 s (A04) à 1,11 s (A02) selon l'attaque.
- SpoofCeleb et ML-ITW : presque aucun silence au début, vrais comme faux.
