## Étape 7, composition des runs

- 6376 mises à jour par run, 12 fichiers chacune (lot 4 × accumulation 3), soit 76512 fichiers vus. Départ de Best_LA_model_for_DF.pth.
- Runs avec SpoofCeleb : 8 fichiers de SpoofCeleb et 4 d'ASVspoof train par mise à jour. T : 12 d'ASVspoof train.
- V, F et G1 : part des vrais dans les places de SpoofCeleb fixée à celle de C1 (9.1 %) ; la classe absente de la liste (faux pour V, vrais pour F) est prise dans ASVspoof train. G1 : famille GradTTS seulement.

| Run | Fichiers | Vrais | Faux | Locuteurs | Vidéos | Segments | Attaques | Passages vrais | Passages faux |
|---|---|---|---|---|---|---|---|---|---|
| T | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| C0_25 | 6479 | 589 | 5890 | 589 | 589 | 589 | A01,A02,A03,A04,A05,A06,A07,A08,A09,A10 | 7.87 | 7.87 |
| C1 | 25927 | 2357 | 23570 | 897 | 1989 | 2357 | A01,A02,A03,A04,A05,A06,A07,A08,A09,A10 | 1.97 | 1.97 |
| C2 | 51007 | 4637 | 46370 | 1063 | 3493 | 4637 | A01,A02,A03,A04,A05,A06,A07,A08,A09,A10 | 1.00 | 1.00 |
| V | 2357 | 2357 | 0 | 897 | 1989 | 2357 | — | 1.97 | — |
| F | 23570 | 0 | 23570 | 897 | 1989 | 2357 | A01,A02,A03,A04,A05,A06,A07,A08,A09,A10 | — | 1.97 |
| G1 | 9428 | 2357 | 7071 | 897 | 1989 | 2357 | A05,A06,A07 | 1.97 | 6.56 |
| L20 | 6479 | 589 | 5890 | 20 | 462 | 589 | A01,A02,A03,A04,A05,A06,A07,A08,A09,A10 | 7.87 | 7.87 |

- Passages = fois que chaque fichier de SpoofCeleb de cette classe est vu, en moyenne.
- Choix du checkpoint : 4000 fichiers asvspoof 2000 (205 vrais), spoofceleb 2000 (286 vrais).
- Évaluation SpoofCeleb : 5000 fichiers de l'eval (500 vrais, 40 locuteurs, attaques A15, A16, A17, A18, A19, A20, A21, A22, A23).
- Locuteurs de L20 : id10041 (32 vidéos), id10423 (31 vidéos), id10368 (28 vidéos), id10245 (26 vidéos), id10997 (25 vidéos), id10064 (25 vidéos), id10756 (25 vidéos), id10634 (23 vidéos), id11053 (23 vidéos), id10536 (22 vidéos), id11181 (22 vidéos), id11146 (21 vidéos), id10820 (21 vidéos), id10353 (21 vidéos), id10589 (21 vidéos), id10448 (21 vidéos), id10902 (20 vidéos), id10256 (20 vidéos), id10252 (19 vidéos), id10056 (19 vidéos).

### Runs ajoutés

- G1b : les vrais de C1 et leurs miroirs de la famille MatchaTTS seulement (A08, A09, A10).
- G3mix : les vrais de C1 et leurs miroirs de A01, A03, A06, une attaque par famille (GradTTS, VITS, jetons). Même nombre d'attaques que G1, seule la variété des familles change.
- Même part de vrais dans les places de SpoofCeleb que C1, V, F et G1.

| Run | Fichiers | Vrais | Faux | Locuteurs | Attaques |
|---|---|---|---|---|---|
| G1 | 9428 | 2357 | 7071 | 897 | A05,A06,A07 |
| G1b | 9428 | 2357 | 7071 | 897 | A08,A09,A10 |
| G3mix | 9428 | 2357 | 7071 | 897 | A01,A03,A06 |

### Runs de la suite

- C1_s2 et G1b_s2 : les listes de C1 et de G1b, graine d'entraînement 2 au lieu de 1234.
- C1sansM et C1sansG : les vrais de C1 et leurs miroirs sauf MatchaTTS (A08, A09, A10), ou sauf GradTTS (A05, A06, A07). Part des vrais dans les places de SpoofCeleb fixée à 9.1 %, comme G1.
- Même nombre de mises à jour, même lot et même règle de choix du checkpoint que les dix premiers runs.

| Run | Fichiers | Vrais | Faux | Locuteurs | Attaques | Graine |
|---|---|---|---|---|---|---|
| C1_s2 | 25927 | 2357 | 23570 | 897 | A01,A02,A03,A04,A05,A06,A07,A08,A09,A10 | 2 |
| G1b_s2 | 9428 | 2357 | 7071 | 897 | A08,A09,A10 | 2 |
| C1sansM | 18856 | 2357 | 16499 | 897 | A01,A02,A03,A04,A05,A06,A07 | 1234 |
| C1sansG | 18856 | 2357 | 16499 | 897 | A01,A02,A03,A04,A08,A09,A10 | 1234 |
