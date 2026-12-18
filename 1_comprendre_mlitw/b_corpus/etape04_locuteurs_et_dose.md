## Étape 4, 4g et 4h : locuteurs, vidéos et dose de SpoofCeleb (sondes, modèle finetune)

### 4g, information de locuteur et de vidéo

Sonde de locuteur : 20 locuteurs, 100 vrais chacun (ASVspoof train ; locuteurs complets de SpoofCeleb
ayant le plus de vrais), régression logistique, 5 plis.

| Repr. | Corpus | Plis | Locuteurs | Exactitude équilibrée % | Hasard % |
|---|---|---|---|---|---|
| conv | ASVspoof | plis aléatoires | 20 | 99.7 | 5.0 |
| conv | SpoofCeleb | plis aléatoires | 20 | 89.5 | 5.0 |
| conv | SpoofCeleb | plis groupés par vidéo | 20 | 75.6 | 5.0 |
| l4 | ASVspoof | plis aléatoires | 20 | 99.9 | 5.0 |
| l4 | SpoofCeleb | plis aléatoires | 20 | 96.9 | 5.0 |
| l4 | SpoofCeleb | plis groupés par vidéo | 20 | 90.9 | 5.0 |
| l8 | ASVspoof | plis aléatoires | 20 | 99.8 | 5.0 |
| l8 | SpoofCeleb | plis aléatoires | 20 | 93.4 | 5.0 |
| l8 | SpoofCeleb | plis groupés par vidéo | 20 | 85.1 | 5.0 |
| l12 | ASVspoof | plis aléatoires | 20 | 98.8 | 5.0 |
| l12 | SpoofCeleb | plis aléatoires | 20 | 86.8 | 5.0 |
| l12 | SpoofCeleb | plis groupés par vidéo | 20 | 78.1 | 5.0 |
| l16 | ASVspoof | plis aléatoires | 20 | 98.9 | 5.0 |
| l16 | SpoofCeleb | plis aléatoires | 20 | 85.0 | 5.0 |
| l16 | SpoofCeleb | plis groupés par vidéo | 20 | 74.7 | 5.0 |
| l20 | ASVspoof | plis aléatoires | 20 | 99.7 | 5.0 |
| l20 | SpoofCeleb | plis aléatoires | 20 | 88.1 | 5.0 |
| l20 | SpoofCeleb | plis groupés par vidéo | 20 | 77.7 | 5.0 |
| l24 | ASVspoof | plis aléatoires | 20 | 98.7 | 5.0 |
| l24 | SpoofCeleb | plis aléatoires | 20 | 83.1 | 5.0 |
| l24 | SpoofCeleb | plis groupés par vidéo | 20 | 69.7 | 5.0 |
| aasist | ASVspoof | plis aléatoires | 20 | 43.2 | 5.0 |
| aasist | SpoofCeleb | plis aléatoires | 20 | 22.5 | 5.0 |
| aasist | SpoofCeleb | plis groupés par vidéo | 20 | 18.8 | 5.0 |

Sonde de vidéo, à l'intérieur de chaque locuteur complet ayant au moins 4 vidéos de 8 vrais ou plus
(8 vrais par vidéo, 5 plis), moyenne sur les locuteurs :

| Repr. | Locuteurs | Exactitude équilibrée moyenne % | Hasard moyen % |
|---|---|---|---|
| conv | 41 | 81.6 | 13.5 |
| l4 | 41 | 86.2 | 13.5 |
| l8 | 41 | 71.1 | 13.5 |
| l12 | 41 | 54.2 | 13.5 |
| l16 | 41 | 52.6 | 13.5 |
| l20 | 41 | 69.6 | 13.5 |
| l24 | 41 | 58.8 | 13.5 |
| aasist | 41 | 28.5 | 13.5 |

### 4g, nombre de locuteurs et de vidéos

S1 (ASVspoof train de C1) plus 400 vrais de SpoofCeleb, chacun avec un miroir tiré au hasard. L20 :
20 locuteurs complets (ceux qui ont le plus de vidéos parmi ceux qui ont au moins 20 vrais dans leurs
2 plus grandes vidéos), 20 vrais chacun, pris dans ces 2 vidéos (« peu ») ou à tour de rôle dans toutes (« beaucoup »).
L100 : 100 locuteurs des seaux (4 vrais chacun, tirés parmi 551 locuteurs éligibles).
Lmax : un vrai par locuteur (400 locuteurs).
5 tirages ; EER du score moyen des tirages [IC 95 %, bootstrap locuteurs] et EER min–max des tirages seuls.

| Repr. | Condition | Extraits SpoofCeleb | EER ML-ITW % [IC] (tirages min–max) | EER In-the-Wild % [IC] (tirages min–max) |
|---|---|---|---|---|
| l8 | S1 seule | 0 | 40.8 [34.8 ; 46.4] (40.8–40.8) | 15.0 [11.6 ; 18.3] (15.0–15.0) |
| l8 | L20 peu de vidéos | 800 | 28.3 [22.0 ; 34.3] (25.0–32.3) | 10.7 [7.8 ; 13.0] (10.3–12.4) |
| l8 | L20 beaucoup de vidéos | 800 | 30.9 [24.3 ; 36.0] (27.5–34.2) | 8.3 [6.3 ; 10.3] (8.3–10.6) |
| l8 | L100 | 800 | 30.9 [24.6 ; 38.0] (29.2–34.0) | 9.0 [7.0 ; 11.0] (9.4–10.5) |
| l8 | Lmax | 800 | 26.9 [21.3 ; 32.5] (26.6–33.1) | 8.0 [6.1 ; 10.0] (7.6–10.5) |
| l24 | S1 seule | 0 | 44.5 [37.0 ; 50.6] (44.5–44.5) | 14.5 [11.3 ; 18.3] (14.5–14.5) |
| l24 | L20 peu de vidéos | 800 | 27.4 [22.2 ; 33.0] (23.8–33.0) | 14.8 [11.7 ; 17.8] (12.7–20.7) |
| l24 | L20 beaucoup de vidéos | 800 | 30.3 [24.1 ; 35.8] (29.4–34.6) | 15.4 [12.5 ; 18.6] (15.3–18.9) |
| l24 | L100 | 800 | 26.8 [21.6 ; 31.8] (26.5–31.6) | 15.4 [12.4 ; 18.4] (15.2–22.9) |
| l24 | Lmax | 800 | 26.3 [21.1 ; 31.2] (26.7–32.3) | 14.1 [11.0 ; 17.2] (14.1–21.8) |
| aasist | S1 seule | 0 | 43.3 [36.3 ; 50.0] (43.3–43.3) | 17.0 [13.3 ; 21.4] (17.0–17.0) |
| aasist | L20 peu de vidéos | 800 | 43.4 [36.1 ; 49.1] (42.9–44.4) | 16.2 [12.8 ; 19.7] (15.4–20.9) |
| aasist | L20 beaucoup de vidéos | 800 | 44.4 [38.0 ; 49.7] (43.8–45.1) | 18.2 [15.1 ; 21.5] (16.2–22.4) |
| aasist | L100 | 800 | 44.7 [38.3 ; 50.2] (44.1–45.3) | 19.3 [15.9 ; 22.5] (16.5–27.3) |
| aasist | Lmax | 800 | 45.1 [38.8 ; 50.4] (44.3–45.9) | 19.5 [16.2 ; 22.6] (19.1–22.6) |

### 4h, courbe de dose

S1 plus une fraction du train de SpoofCeleb (chaque segment avec ses 10 miroirs), fractions emboîtées ; 5 tirages
sous 1 %. Figure : `E4_locuteurs_dose/4h_courbe_dose.png`.

| Repr. | Condition | Extraits SpoofCeleb | EER ML-ITW % [IC] (tirages min–max) | EER In-the-Wild % [IC] (tirages min–max) |
|---|---|---|---|---|
| l8 | S1 seule | 0 | 40.8 [34.8 ; 46.4] (40.8–40.8) | 15.0 [11.6 ; 18.3] (15.0–15.0) |
| l8 | 0.1 % | 2596 | 28.2 [22.9 ; 34.0] (27.0–33.6) | 7.9 [5.9 ; 9.9] (8.6–9.8) |
| l8 | 0.25 % | 6479 | 26.8 [21.4 ; 32.5] (24.0–29.1) | 8.4 [6.3 ; 10.7] (8.7–12.2) |
| l8 | 0.5 % | 12958 | 26.0 [20.6 ; 31.6] (25.2–29.6) | 9.0 [6.9 ; 11.3] (9.5–10.8) |
| l8 | 1 % | 25927 | 29.1 [23.4 ; 34.5] (29.1–29.1) | 10.5 [8.2 ; 13.1] (10.5–10.5) |
| l8 | 2 % | 51007 | 28.7 [23.0 ; 34.1] (28.7–28.7) | 11.4 [8.9 ; 14.0] (11.4–11.4) |
| l24 | S1 seule | 0 | 44.5 [37.0 ; 50.6] (44.5–44.5) | 14.5 [11.3 ; 18.3] (14.5–14.5) |
| l24 | 0.1 % | 2596 | 26.3 [21.5 ; 31.0] (26.4–30.0) | 17.8 [14.1 ; 21.4] (17.8–24.6) |
| l24 | 0.25 % | 6479 | 25.7 [20.6 ; 30.4] (25.4–31.1) | 19.1 [15.2 ; 23.3] (20.1–24.5) |
| l24 | 0.5 % | 12958 | 25.2 [20.3 ; 29.9] (24.6–28.2) | 20.7 [16.4 ; 25.0] (21.4–27.1) |
| l24 | 1 % | 25927 | 27.0 [22.0 ; 32.3] (27.0–27.0) | 26.4 [21.9 ; 30.5] (26.4–26.4) |
| l24 | 2 % | 51007 | 28.9 [23.2 ; 34.0] (28.9–28.9) | 21.0 [17.3 ; 24.8] (21.0–21.0) |
| aasist | S1 seule | 0 | 43.3 [36.3 ; 50.0] (43.3–43.3) | 17.0 [13.3 ; 21.4] (17.0–17.0) |
| aasist | 0.1 % | 2596 | 47.2 [40.1 ; 52.9] (46.4–48.0) | 15.8 [12.9 ; 19.1] (15.8–23.5) |
| aasist | 0.25 % | 6479 | 48.4 [41.9 ; 53.8] (47.3–49.6) | 18.1 [15.3 ; 21.3] (17.2–24.6) |
| aasist | 0.5 % | 12958 | 48.1 [41.5 ; 53.5] (47.6–49.1) | 19.4 [16.5 ; 22.3] (18.6–23.1) |
| aasist | 1 % | 25927 | 47.7 [41.3 ; 53.3] (47.7–47.7) | 19.9 [17.0 ; 22.9] (19.9–19.9) |
| aasist | 2 % | 51007 | 47.7 [41.1 ; 53.1] (47.7–47.7) | 19.4 [16.7 ; 22.5] (19.4–19.4) |

Part du gain de 2 % atteinte (gain = EER de S1 seule − EER de la fraction ; score moyen des tirages), en % :

| Repr. | Test | 0.1 % | 0.25 % | 0.5 % | 1 % | 2 % |
|---|---|---|---|---|---|---|
| l8 | ML-ITW | 104 | 116 | 123 | 97 | 100 |
| l8 | In-the-Wild | 200 | 185 | 169 | 126 | 100 |
| l24 | ML-ITW | 117 | 121 | 124 | 112 | 100 |
| l24 | In-the-Wild | 51 | 71 | 96 | 183 | 100 |
| aasist | ML-ITW | 87 | 114 | 108 | 100 | 100 |
| aasist | In-the-Wild | -49 | 44 | 99 | 117 | 100 |
