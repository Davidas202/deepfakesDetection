# Étape 14b, canal audio de ML-ITW et perte du run augmenté

temoin, EER ML-ITW 21.8 %, seuil 7.74
aug, EER ML-ITW 28.5 %, seuil 1.87

## 1. Fréquences d'échantillonnage d'origine (nombre d'extraits)

sr              16000
langue  classe       
anglais faux     1133
        vrai     4392
autres  faux     2630
        vrai     8895

## 2. Médianes des mesures par langue et par classe

langue               anglais                autres           
classe                  faux       vrai       faux       vrai
sr                 16000.000  16000.000  16000.000  16000.000
niveau_dbfs          -20.887    -20.767    -17.171    -21.988
bruit_dbfs           -39.151    -41.911    -31.944    -40.843
rsb_db                24.736     26.217     18.984     23.317
silence_numerique      0.000      0.000      0.000      0.000
ecretage               0.000      0.000      0.000      0.000
bande_99_hz         4281.250   4078.125   4234.375   4101.562
bande_99_rel           0.535      0.510      0.529      0.513
coupure_hz          8000.000   8000.000   8000.000   8000.000
energie_4k             0.012      0.011      0.011      0.011
energie_7k             0.001      0.001      0.001      0.001
duree_s                3.620      4.324      3.396      3.300

## 3. Classifieur canal seul (plis groupés par locuteur)

Durée exclue. AUC 0,5 = le canal ne dit rien sur la classe.

 groupe  locuteurs  AUC canal  AUC durée seule  AUC témoin  AUC aug
 ML-ITW        110      0.756            0.486       0.846    0.782
anglais         36      0.689            0.535       0.858    0.743
 autres         82      0.740            0.444       0.846    0.809

## 4. Extraits basculés entre le témoin et c8_mlp_aug

AUC univariée de chaque mesure pour séparer basculés et non basculés (0,5 = aucune différence).


anglais, faux acceptés par aug, médianes

                   non basculés   basculés
sr                    16000.000  16000.000
niveau_dbfs             -19.556    -20.953
bruit_dbfs              -36.096    -46.035
rsb_db                   23.817     29.564
silence_numerique         0.000      0.000
ecretage                  0.000      0.000
bande_99_hz            3687.500   4664.062
bande_99_rel              0.461      0.583
coupure_hz             8000.000   8000.000
energie_4k                0.008      0.016
energie_7k                0.000      0.001
duree_s                   3.524      3.811

anglais, vrais rejetés par aug, médianes

                   non basculés   basculés
sr                    16000.000  16000.000
niveau_dbfs             -20.799    -24.391
bruit_dbfs              -42.274    -41.952
rsb_db                   26.471     23.205
silence_numerique         0.000      0.000
ecretage                  0.000      0.000
bande_99_hz            3906.250   5140.625
bande_99_rel              0.488      0.643
coupure_hz             8000.000   8000.000
energie_4k                0.009      0.022
energie_7k                0.001      0.001
duree_s                   4.484      3.940

autres, faux acceptés par aug, médianes

                   non basculés   basculés
sr                    16000.000  16000.000
niveau_dbfs             -15.748    -17.903
bruit_dbfs              -29.952    -36.508
rsb_db                   17.751     25.483
silence_numerique         0.000      0.000
ecretage                  0.000      0.000
bande_99_hz            4359.375   3289.062
bande_99_rel              0.545      0.411
coupure_hz             8000.000   8000.000
energie_4k                0.012      0.007
energie_7k                0.001      0.000
duree_s                   3.264      3.220

autres, vrais rejetés par aug, médianes

                   non basculés   basculés
sr                    16000.000  16000.000
niveau_dbfs             -22.333    -25.003
bruit_dbfs              -42.292    -41.099
rsb_db                   23.781     21.903
silence_numerique         0.000      0.000
ecretage                  0.000      0.000
bande_99_hz            4242.188   4476.562
bande_99_rel              0.530      0.560
coupure_hz             8000.000   8000.000
energie_4k                0.012      0.014
energie_7k                0.001      0.001
duree_s                   3.300      3.300

 langue               bascule    n  basculés  sr  niveau_dbfs  bruit_dbfs  rsb_db  silence_numerique  ecretage  bande_99_hz  bande_99_rel  coupure_hz  energie_4k  energie_7k  duree_s
anglais faux acceptés par aug  854       276 0.5        0.458       0.344   0.673              0.601     0.585        0.567         0.567       0.502       0.588       0.548    0.537
anglais vrais rejetés par aug 3610       289 0.5        0.386       0.541   0.347              0.451     0.501        0.668         0.668       0.466       0.678       0.588    0.440
 autres faux acceptés par aug 2087        90 0.5        0.402       0.305   0.733              0.524     0.483        0.347         0.347       0.462       0.372       0.378    0.512
 autres vrais rejetés par aug 6775      1064 0.5        0.417       0.536   0.384              0.498     0.484        0.517         0.517       0.490       0.540       0.511    0.506

## 5. Dépendance au canal à classe fixée (Spearman entre le score et la prédiction canal seul)

Plus |rho| est grand, plus le score du modèle suit le canal à l'intérieur d'une même classe.

 langue classe    n  rho temoin  rho aug
anglais  vrais 4392       0.183    0.005
anglais   faux 1133       0.110    0.038
 autres  vrais 8895       0.306    0.212
 autres   faux 2630       0.480    0.433

## 6. Locuteurs qui portent la perte

                          n  vrais       sr  coupure_hz  rsb_db  silence  erreurs_temoin  erreurs_aug  en_plus
speaker        langue                                                                                         
xi             autres   950    840  16000.0      8000.0   23.72     0.00              66          188      122
xiaochibaihezi autres   186    180  16000.0      8000.0   12.08     0.00              30          131      101
SteveJobs      anglais  919    743  16000.0      8000.0   24.88     0.00             163          254       91
DobbyLee       anglais  123      0  16000.0      8000.0   44.44     0.05              38          110       72
ningning       autres   166    153  16000.0      8000.0   22.03     0.00              35          103       68
macron         autres   178    173  16000.0      8000.0   22.85     0.00               7           75       68
lula           autres   280    255  16000.0      8000.0   25.43     0.00              93          159       66
dongqing       autres   311    229  16000.0      8000.0   25.26     0.00              26           84       58
zhanglinghe    autres   225    212  16000.0      8000.0   15.75     0.00              31           85       54
milei          anglais  261      0  16000.0      8000.0   31.17     0.01              34           86       52
hengbinliuxing autres   150    150  16000.0      8000.0   24.32     0.00              33           81       48
putin          autres   299    257  16000.0      8000.0   24.84     0.00              33           78       45
FriedrichMerz  anglais  206    206  16000.0      8000.0   28.02     0.00               4           46       42
luoxiang       autres   662    630  16000.0      8000.0   22.17     0.00              69          108       39
bentianguiyou  autres   208    208  16000.0      8000.0   21.45     0.00               8           47       39
