# Banc d'essai des modèles de sons

Généré le 2026-12-20 22:11 par `benchmark/bench_sound.py` (5 plis groupés, graine 42, 25 epochs max pour les modèles entraînés).

Données : background 360 extraits / 264 groupes, coup_de_feu 170 extraits / 21 groupes, moteur 40 extraits / 34 groupes, tronconneuse 40 extraits / 22 groupes.

| modèle | F1 macro | exactitude équilibrée | fausses alertes | événements manqués | rappel tir | **biais** : ambiance seule prise pour un tir | latence 5 s (CPU) | paramètres |
|---|---|---|---|---|---|---|---|---|
| **clap_probe** | 0.997 ± 0.007 | 0.999 ± 0.001 | 0.3 % | 0.0 % | 100.0 % | 95.9 % (170 morceaux) | 257 ms | 28.19 M |
| **ast_probe** | 0.983 ± 0.019 | 0.985 ± 0.015 | 0.3 % | 0.4 % | 99.4 % | 98.2 % (170 morceaux) | 1928 ms | 86.19 M |
| **panns_probe** | 0.959 ± 0.024 | 0.959 ± 0.023 | 1.9 % | 2.0 % | 98.2 % | 57.1 % (170 morceaux) | 172 ms | 81.84 M |
| **mobilenet_mel** | 0.792 ± 0.058 | 0.891 ± 0.042 | 23.3 % | 0.0 % | 94.7 % | 32.9 % (170 morceaux) | 33 ms | 1.52 M |
| **soundcnn** | 0.715 ± 0.099 | 0.745 ± 0.128 | 11.4 % | 12.3 % | 94.1 % | 1.2 % (170 morceaux) | 11 ms | 0.58 M |
| **clap_zeroshot** | 0.559 ± 0.037 | 0.786 ± 0.036 | 70.6 % | 0.4 % | 97.6 % | 78.2 % (170 morceaux) | 268 ms | 28.19 M |

Moyenne ± écart-type sur les plis. Fausses alertes = fond sonore classé comme événement ; événements manqués = tir / moteur / tronçonneuse classé comme fond sonore.

**Biais** : dans chaque enregistrement de tir de test, on découpe un morceau d'ambiance seule, loin de la détonation. Il ne contient aucun tir : un modèle qui répond quand même « coup de feu » a appris à reconnaître la forêt du Belize (tous nos tirs y ont été enregistrés) et non la détonation. Plus c'est bas, mieux c'est.

## clap_probe

CLAP (LAION, encodeur audio HTSAT), embedding 512 + régression logistique

| classe | précision | rappel | F1 |
|---|---|---|---|
| background | 1.000 | 0.997 | 0.999 |
| coup_de_feu | 1.000 | 1.000 | 1.000 |
| moteur | 1.000 | 1.000 | 1.000 |
| tronconneuse | 0.976 | 1.000 | 0.988 |

Matrice de confusion (tous plis, lignes = vérité) :

```
              backgrou coup_de_   moteur tronconn
background         359        0        0        1
coup_de_feu          0      170        0        0
moteur               0        0       40        0
tronconneuse         0        0        0       40
```

## ast_probe

Audio Spectrogram Transformer (MIT), pré-entraîné AudioSet, embedding 768 + régression logistique

| classe | précision | rappel | F1 |
|---|---|---|---|
| background | 0.997 | 0.997 | 0.997 |
| coup_de_feu | 1.000 | 0.994 | 0.997 |
| moteur | 0.974 | 0.950 | 0.962 |
| tronconneuse | 0.952 | 1.000 | 0.976 |

Matrice de confusion (tous plis, lignes = vérité) :

```
              backgrou coup_de_   moteur tronconn
background         359        0        1        0
coup_de_feu          1      169        0        0
moteur               0        0       38        2
tronconneuse         0        0        0       40
```

## panns_probe

PANNs CNN14 (Kong et al.), pré-entraîné AudioSet, embedding 2048 + régression logistique

| classe | précision | rappel | F1 |
|---|---|---|---|
| background | 0.986 | 0.981 | 0.983 |
| coup_de_feu | 0.971 | 0.982 | 0.977 |
| moteur | 0.925 | 0.925 | 0.925 |
| tronconneuse | 0.950 | 0.950 | 0.950 |

Matrice de confusion (tous plis, lignes = vérité) :

```
              backgrou coup_de_   moteur tronconn
background         353        5        2        0
coup_de_feu          3      167        0        0
moteur               1        0       37        2
tronconneuse         1        0        1       38
```

## mobilenet_mel

MobileNetV3-small pré-entraîné ImageNet, ré-entraîné sur log-mel 8 kHz

| classe | précision | rappel | F1 |
|---|---|---|---|
| background | 1.000 | 0.767 | 0.868 |
| coup_de_feu | 0.947 | 0.947 | 0.947 |
| moteur | 0.323 | 1.000 | 0.488 |
| tronconneuse | 0.850 | 0.850 | 0.850 |

Matrice de confusion (tous plis, lignes = vérité) :

```
              backgrou coup_de_   moteur tronconn
background         276        8       70        6
coup_de_feu          0      161        9        0
moteur               0        0       40        0
tronconneuse         0        1        5       34
```

## soundcnn

SoundCNN (le nôtre) : petit CNN entraîné de zéro sur log-mel 8 kHz

| classe | précision | rappel | F1 |
|---|---|---|---|
| background | 0.911 | 0.886 | 0.899 |
| coup_de_feu | 0.904 | 0.941 | 0.922 |
| moteur | 0.436 | 0.425 | 0.430 |
| tronconneuse | 0.659 | 0.725 | 0.690 |

Matrice de confusion (tous plis, lignes = vérité) :

```
              backgrou coup_de_   moteur tronconn
background         319       10       18       13
coup_de_feu          6      160        4        0
moteur              18        3       17        2
tronconneuse         7        4        0       29
```

## clap_zeroshot

CLAP zéro-shot : comparaison avec des descriptions textuelles, aucun entraînement

| classe | précision | rappel | F1 |
|---|---|---|---|
| background | 0.991 | 0.294 | 0.454 |
| coup_de_feu | 0.619 | 0.976 | 0.758 |
| moteur | 0.227 | 0.875 | 0.361 |
| tronconneuse | 0.494 | 1.000 | 0.661 |

Matrice de confusion (tous plis, lignes = vérité) :

```
              backgrou coup_de_   moteur tronconn
background         106      102      116       36
coup_de_feu          1      166        3        0
moteur               0        0       35        5
tronconneuse         0        0        0       40
```
