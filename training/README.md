# Training : entraînement des modèles

Ce dossier produit les modèles utilisés par le serveur. Chaque script écrit
`../serveur/models/<tâche>/model.onnx` et `meta.json`. Le serveur les charge
au démarrage : il n'y a rien d'autre à configurer.

| tâche   | script            | entrée | méthode |
|---------|-------------------|--------|---------|
| `smoke` | `train_image.py --task smoke` | photo | transfert d'apprentissage (MobileNetV3 pré-entraîné ImageNet) |
| `fauna` | `train_image.py --task fauna` | photo | idem |
| `sound` | `train_audio.py`  | WAV    | spectrogramme log-mel + petit réseau convolutif |

Le prétraitement (redimensionnement et normalisation des images, spectrogrammes
des sons) est **importé du serveur** (`mediaserver.preprocess`). Le modèle voit
donc exactement les mêmes entrées à l'entraînement et en production.

## Installation

```bash
cd training
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # sans GPU
pip install -r requirements.txt
```

Avec une carte NVIDIA, installer `torch` normalement (sans `--index-url`) : les
scripts utilisent le GPU automatiquement.

## Organisation des données

Un sous-dossier par classe. Le nom du dossier devient le label renvoyé à
l'appli et au serveur central. Utiliser des minuscules, sans espace ni accent :
`chat_forestier`, `coup_de_feu`.

**`background` est obligatoire** : c'est la classe « rien à signaler ». Elle
contient des photos sans fumée, des photos sans animal (vent dans les
branches, nuit vide) et du bruit de forêt sans événement (vent, pluie,
insectes). Sans elle, le modèle répond toujours quelque chose.

```
data/raw/fauna/                 data/raw/smoke/          data/raw/sound/
├── background/                 ├── background/          ├── background/
├── chevreuil/                  └── smoke/               ├── coup_de_feu/
├── sanglier/                                            ├── tronconneuse/
├── renard/                                              ├── moteur/
├── lynx/                                                └── chouette_hulotte/
└── chat_forestier/
```

Répartition en train / val / test (70 / 15 / 15 par défaut, classe par classe) :

```bash
python prepare_dataset.py data/raw/fauna data/fauna
python prepare_dataset.py data/raw/smoke data/smoke
python prepare_dataset.py data/raw/sound data/sound
```

Les rafales d'un piège photo se ressemblent beaucoup. Si une image d'une rafale
est dans `train` et une autre dans `test`, le score de test est trop flatteur.
Pour l'éviter, ranger chaque rafale dans son propre sous-dossier et ajouter
`--group-by-folder`.

`data/` est ignoré par git : les jeux de données sont trop gros. Il faut les
partager autrement (disque, Drive...).

### Sons : import automatique (ESC-50 + Katsis)

```bash
python import_sound_datasets.py        # ~ 700 Mo à télécharger, une seule fois
python prepare_dataset.py data/raw/sound data/sound --group-by-folder
python train_audio.py --data data/sound --sample-rate 8000
```

Ce que fait le script :
- **ESC-50** (CC BY-NC) : `chainsaw` → `tronconneuse`, `engine` → `moteur`.
  Pluie, vent, criquets, insectes, oiseaux, orage, corneille, grenouille et
  gouttes d'eau vont dans → `background`.
- **Katsis 2022** (CC BY 4.0, forêt tropicale du Belize) : 747 coups de feu
  → `coup_de_feu`, et 1 000 sons de fond → `background`.
- Il écrit `data/raw/sound/SOURCES.md`, avec les citations à reprendre dans
  le rapport.

Deux précautions :
- **`--group-by-folder` est indispensable.** Le script range ensemble les
  extraits d'un même enregistrement (un tir contrôlé a été capté par 13
  micros en même temps). Sans cette option, ils se répartiraient entre train
  et test, et le score serait faussement bon.
- **`--sample-rate 8000` est indispensable.** Katsis est enregistré à 8 kHz,
  ESC-50 à 44,1 kHz. Sans cette option, le modèle apprendrait « son sans
  aigus = coup de feu ». À 8 kHz, tous les sons ont la même bande de
  fréquences, comme ceux qu'enverront les micros. Le serveur lit cette
  fréquence dans `meta.json` et s'adapte tout seul.

Il manque encore les oiseaux à suivre (`chouette_hulotte`…). On peut les
prendre sur xeno-canto (compte gratuit nécessaire). Il faut aussi des sons
d'ambiance d'une forêt locale, enregistrés au téléphone.

### Où trouver des données

- **Faune** : vos propres photos et pièges photo, les photos « research grade »
  d'iNaturalist ou de GBIF pour les espèces locales (chevreuil, sanglier,
  renard, lynx, chat forestier...). Viser au moins 100 à 200 images par espèce.
- **Fumée** : D-Fire, FIgLib/HPWREN (caméras de surveillance de feux de forêt),
  et pour `background` des paysages forestiers avec brume, nuages et contre-jour.
  Ce sont les sources classiques de fausses alertes.
- **Sons** : ESC-50 (`chainsaw`, `engine`...), UrbanSound8K (`gun_shot`,
  `engine_idling`), FSD50K, et Xeno-canto pour les oiseaux. Convertir en WAV.
  Découper en extraits de quelques secondes centrés sur l'événement.

Vérifier la licence de chaque jeu (plusieurs sont non commerciaux) et la citer
dans le rapport.

## Entraîner

```bash
python train_image.py --task fauna --data data/fauna
python train_image.py --task smoke --data data/smoke
python train_audio.py --data data/sound
```

Options utiles : `--epochs`, `--batch-size`, `--arch efficientnet_b0` (plus
précis mais plus lent), `--size 320` (images plus grandes, utile pour une fumée
lointaine), `--clip-seconds 3` (sons), `--dry-run` (n'écrase pas le modèle du
serveur), `--out` (autre dossier de sortie).

À la fin de l'entraînement :
- les poids du meilleur epoch de validation sont conservés (arrêt anticipé) ;
- si `test/` existe, l'exactitude, la précision et le rappel par classe et la
  matrice de confusion s'affichent ;
- le modèle est exporté en ONNX. L'export est vérifié : ONNX Runtime doit
  donner les mêmes sorties que PyTorch ;
- l'ancien modèle est gardé en `model.prev.onnx` / `meta.prev.json` pour
  revenir en arrière.

`meta.json` contient les classes, les paramètres de prétraitement, les
effectifs, les métriques et l'historique des epochs (pratique pour les courbes
du rapport).

## Évaluer comme en production

```bash
python evaluate.py --task fauna --data data/fauna/test
python evaluate.py --task smoke --data data/smoke/test --report 0.3 --confident 0.8
```

Ce script passe par le code du serveur : ONNX, découpage des sons en fenêtres
et seuils de décision. Il compte les détections correctes, celles à vérifier,
les animaux manqués et les fausses alertes. C'est le chiffre à mettre dans le
rapport. Il sert aussi à choisir les seuils, que l'on règle ensuite côté
serveur avec les variables `MEDIA_<TÂCHE>_REPORT` et `MEDIA_<TÂCHE>_CONFIDENT`.

## Vérifier la chaîne sans données réelles

```bash
python make_fake_dataset.py /tmp/fake
python train_image.py --task fauna --data /tmp/fake/fauna --epochs 2 --no-pretrained --workers 0 --out /tmp/fake/models
python train_audio.py --data /tmp/fake/sound --epochs 2 --workers 0 --out /tmp/fake/models
python evaluate.py --task sound --data /tmp/fake/sound/test --models /tmp/fake/models
```

Les modèles obtenus n'ont aucune valeur (carrés de couleur, sinusoïdes). Ne pas
les copier dans `serveur/models`. La CI lance ces mêmes commandes
(`training-smoke`).

## Réentraînement avec les corrections des gardes

Les scénarios « validation / correction d'une observation » et « fausse
alerte » demandent d'ajouter les images corrigées au jeu de données. Le
serveur conserve les médias (`storage/`) et leur chemin est dans la mesure
envoyée au serveur central (`media`). Quand l'API saura exporter les
observations validées, il suffira de copier chaque média dans
`data/raw/<tâche>/<label corrigé>/`, puis de relancer `prepare_dataset.py` et
l'entraînement.
