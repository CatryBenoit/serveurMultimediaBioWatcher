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

### Sons : import automatique (ESC-50 + Vietnam + Katsis)

```bash
python import_sound_datasets.py        # ~ 1 Go à télécharger (GitHub + Zenodo), une seule fois
python prepare_dataset.py data/raw/sound data/sound --group-by-folder --val 0.15 --test 0.15
python train_audio.py --data data/sound --sample-rate 8000 --epochs 40
python evaluate.py --task sound --data data/sound/test
```

Ce que fait le script :
- **ESC-50** (CC BY-NC) : `chainsaw` → `tronconneuse`, `engine` → `moteur`.
  Pluie, vent, criquets, insectes, oiseaux, orage, corneille, grenouille et
  gouttes d'eau vont dans → `background`.
- **Vietnam, Vu et al. 2024** (CC BY 4.0, parc de Chu Mom Ray, smartphones à
  16 kHz) : 91 coups de feu → `coup_de_feu`, et 1 000 sons de forêt tirés au
  hasard parmi ~3 000 → `background`. Un groupe par enregistrement d'origine.
  L'archive contient aussi **510 tirs Katsis (Belize)**, rangés en `belize_*`.
- **Katsis 2022** (CC BY 4.0, Belize), facultatif : `--only katsis --katsis
  <zip Mendeley>` ajoute ses 35 000 fonds sonores (téléchargement manuel). Les
  tirs Katsis de l'archive Vietnam sont alors ignorés pour ne pas les compter
  deux fois.

**Modèle du 27/12/2026** (`20261227-1205-soundcnn32`, ancien gardé en
`model.prev.onnx`), comparé à l'ancien sur le même test (groupes jamais vus à
l'entraînement, seuils du serveur) :

| test | ancien modèle | nouveau modèle |
|---|---|---|
| 552 sons d'une forêt vietnamienne inconnue : fausses alertes | **28 %** (presque toutes « moteur ») | **0,2 %** |
| 12 tirs vietnamiens trouvés | 8 | 10 |
| 56 tirs du Belize trouvés | 56 | 56 |
| ESC-50 (50 fonds, 6 moteurs, 5 tronçonneuses) : fonds pris pour un événement | 12 % | 22 % (surtout « tronçonneuse ») |
| exactitude globale (681 sons) | 75 % | 98 % |

L'ancien modèle avait peut-être vu une partie des extraits ESC-50 de ce test
(autre répartition), ce qui l'avantage sur cette ligne. Le point faible reste
`tronconneuse` et `moteur` : 40 exemples chacun seulement. Le jeu RFCx Frugal
AI (voir [DATASETS.md](DATASETS.md), accès à demander) est la prochaine étape.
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

### Faune : DeepFaune, sans entraînement

Au lieu d'entraîner `fauna` nous-mêmes, on peut utiliser le modèle du projet
DeepFaune (CNRS). Il a été entraîné sur des centaines de milliers de photos de
pièges photo françaises. La v1.5 (septembre 2026, classifieur ViT-L DINOv3)
reconnaît 40 espèces ou groupes, dont chevreuil, sanglier, renard, lynx et
chat. Le script prend aussi en charge les versions 1.0 à 1.4. Son README annonce, par exemple, 97,9 % de
réussite sur le chevreuil, 98,9 % sur le sanglier et 100 % sur le lynx, sur
des sites jamais vus.

1. Récupérer le code DeepFaune (https://plmlab.math.cnrs.fr/deepfaune/software)
   et y déposer les deux fichiers de poids indiqués dans son README
   (https://pbil.univ-lyon1.fr/software/download/deepfaune/).
2. Exporter :

```bash
pip install timm ultralytics dill   # seulement pour l'export
python export_deepfaune.py --deepfaune ~/deepfaune --check-images ~/photos_de_pieges
```

Le script écrit `../serveur/models/fauna/` : `detector.onnx`, `classifier.onnx`
et `meta.json`, avec `"pipeline": "detect_classify"`. Les anciens fichiers
sont gardés en `*.prev.*`. Le serveur fonctionne alors en deux étapes :
1. le détecteur trouve l'animal ;
2. le serveur recadre l'image autour de lui et le classifieur nomme l'espèce.

La réponse contient aussi la boîte de l'animal (`box`).

À savoir :
- **`--check-images` est fortement conseillé.** Chaque photo passe dans le
  logiciel d'origine et dans le serveur, et le script compte les réponses
  identiques. C'est ce qui garantit que notre prétraitement (redimensionnement,
  recadrage) est le bon.
- **Confiance** = confiance du détecteur × probabilité de l'espèce. Un animal
  flou ou une espèce douteuse passent donc en « à vérifier ».
- **`chat` est toujours « à vérifier »** (`verify_labels` dans `meta.json`) :
  DeepFaune ne distingue pas le chat forestier du chat domestique.
- Les personnes et les véhicules détectés ne sont pas signalés par la tâche
  `fauna` : ils valent `background`.
- **Poids** : environ 1,2 Go pour le classifieur (ViT-L). Ils ne vont pas dans
  git (voir `.gitignore`) : les copier sur le serveur ou dans le volume Docker.
  Il faut compter de l'ordre d'une seconde par photo sur CPU (à mesurer).
- **Licence** : poids CC BY-SA 4.0 depuis la v1.5 (CC BY-NC-SA, non
  commercial, jusqu'à la v1.3). Il faut citer DeepFaune (Rigoudy et al. 2023)
  et partager les fichiers exportés sous la même licence. Le code est sous
  CeCILL. La licence lue dans le README de DeepFaune est recopiée dans `meta.json`.
- **Poids avec objets Python** : les poids v1.5 contiennent aussi les
  transformations torchvision. Le script autorise ces classes, et elles seules.
  Tout autre objet demande `--trust-checkpoint`.

### Faune de Guyane : SpeciesNet, sans entraînement

DeepFaune ne connaît que la faune d'Europe : en Guyane, un jaguar serait
rangé dans « lynx » ou « chat ». Pour les photos prises en Guyane, le serveur
utilise **SpeciesNet** (Google, Apache-2.0), qui fonctionne en trois temps :
1. MegaDetector v5 (MIT) trouve l'animal ;
2. un classifieur EfficientNetV2-M le nomme parmi 2 509 classes ;
3. les règles de SpeciesNet retirent les espèces absentes de Guyane (code
   pays `GUF`) et remontent au genre ou à la famille quand l'espèce est douteuse.

```bash
pip install speciesnet   # seulement pour l'export
python export_speciesnet.py --check-images ~/photos_de_pieges
```

Le script télécharge le modèle depuis Kaggle (public, sans compte) et
MegaDetector depuis GitHub dans `data/downloads/`. Il écrit
`../serveur/models/fauna-guyane/` :
- `detector.onnx` et `classifier.onnx` (environ 780 Mo, hors git : le détecteur est enregistré en float32) ;
- `speciesnet.json` : taxonomie et espèces interdites en Guyane ;
- `meta.json` : les labels et un bloc `region` qui délimite la Guyane.

Le serveur garde DeepFaune (`models/fauna/`) pour le reste : c'est la
position (`lat` / `lon`) de la photo qui choisit le modèle. Une photo sans
position passe dans DeepFaune.

Vérifications faites par le script :
- les deux réseaux ONNX contre PyTorch ;
- les règles du serveur (`mediaserver/speciesnet.py`) contre celles du paquet
  `speciesnet`, sur 4 000 sorties tirées au hasard : elles doivent être identiques ;
- avec `--check-images`, chaque photo passe dans SpeciesNet d'origine et dans
  le serveur.

À savoir :
- **430 espèces possibles en Guyane** sur 2 509, dont jaguar, puma, ocelot,
  tapir, pécaris, agouti, paca, daguets et fourmiliers. Une espèce douteuse
  donne un groupe (`genre_panthera`, `felides`, `mammiferes`). `animal`
  (animal vu mais non nommé) est toujours « à vérifier ».
- **Noms en français** (`jaguar`, `tapir_terrestre`, `pecari_a_collier`,
  `agouti_dore`, `biche_rouge`), lus dans `speciesnet_noms_fr.csv` :
  - espèces, genres, ordres, classes : noms vernaculaires de **TAXREF**
    (Muséum national d'Histoire naturelle et OFB, Licence Ouverte v2.0, à
    citer), qui donne les noms d'usage en Guyane (`pac` pour le paca,
    `biche_rouge` pour le daguet rouge) ;
  - familles : forme française en -idés (`felides`, `cervides`, `tayassuides`) ;
  - sans nom français : nom scientifique (`patagioenas_cayennensis`), ou
    `genre_xxx` pour un genre.
  Le fichier se corrige à la main (colonne `nom_francais`, `source` = `manuel`
  pour forcer le nom d'une famille), puis `python export_speciesnet.py
  --tables-only` reconstruit les labels sans réexporter les réseaux.
  `--fetch-french-names` complète le fichier depuis l'API TAXREF (internet).
  La colonne `guyane` donne le statut TAXREF (présent, introduit, absent…) :
  quelques espèces que SpeciesNet autorise en Guyane y sont « absent » ou
  « douteux » (chat domestique, mouton, tapeti…). `meta.json` garde aussi
  `labels_en` (noms anglais de SpeciesNet) et `labels_sci` (noms scientifiques).
- **Une boîte par photo** : SpeciesNet classe chaque animal détecté, le serveur
  ne classe que le plus sûr (une réponse par photo, comme DeepFaune).
- Humains, véhicules, photos vides et « inconnu » valent `background`.
- **Lent sur CPU : 3,2 s par photo** (médiane sur 10 photos, 27/12/2026),
  contre 0,75 s pour DeepFaune. MegaDetector v5 travaille en 1280 px.
- **Vérifié le 27/12/2026** sur les 41 photos de test de DeepFaune (faune
  d'Europe, analysée comme si elle était en Guyane) : même verdict animal / rien
  41/41, même nom 28/28, boîtes identiques (IoU ≥ 0,996), écart de score
  ≤ 0,001. Exemple : le sanglier, absent de Guyane, devient `suides`.
  Le modèle n'a pas été mesuré sur des photos de Guyane : aucune base publique
  de photos guyanaises n'a été trouvée (voir DATASETS.md).
- `--tables-only` refait `speciesnet.json` et les labels sans réexporter les réseaux.

### Fumée : modèle Pyronear, sans entraînement

```bash
pip install -r requirements.txt
python import_pyronear.py --revision v8.3.0          # 31 Mo, écrit ../serveur/models/smoke/
# facultatif : mesurer sur Pyro-SDIS et comparer au logiciel d'origine (pip install ultralytics dill)
python import_pyronear.py --revision v8.3.0 --eval chemin/val-00000-of-00001.parquet --check
```

- **Modèle** : [pyronear/yolov11s](https://huggingface.co/pyronear/yolov11s),
  détecteur YOLO11s à une classe en 1024 px, celui des caméras Pyronear
  (pyro-engine). Le serveur l'utilise en `"pipeline": "detect"` et prépare
  les images comme pyro-engine (carré avec bandes grises, boîtes de plus de
  40 % de la largeur ignorées). Il renvoie la position de la fumée (`box`).
- **Résultats** sur la validation Pyro-SDIS (1 129 images : 981 fumées et 148
  fausses fumées difficiles, nuages ou brume, déjà prises pour des fumées par
  les caméras) :

  | seuil | fumées trouvées | fausses alertes | précision |
  |---|---|---|---|
  | 0,2 (`report`, à vérifier) | 92,6 % | 6,8 % | 98,9 % |
  | 0,3 | 89,2 % | 4,0 % | 99,3 % |
  | 0,5 (`confident`, alerte) | 68,4 % | 1,4 % | 99,7 % |
  | 0,8 | 7,5 % | 0 % | 100 % |

  Les seuils du serveur (`MEDIA_SMOKE_REPORT` / `MEDIA_SMOKE_CONFIDENT`) sont
  donc 0,20 et 0,50. Ces chiffres sont **probablement optimistes** : Pyronear a
  entraîné son modèle sur des images de la même source. À remesurer sur les
  photos de vos caméras.
- **Fidélité** : avec le même prétraitement, le serveur et Ultralytics (best.pt)
  donnent sur 100 images des confiances à 0,015 près et des boîtes qui se
  recouvrent à plus de 88 %.
- **Licence AGPL-3.0** (poids entraînés avec Ultralytics) : un service qui
  utilise le modèle doit publier son code source. Le dépôt BioWatcher est
  public, ce qui suffit tant qu'il le reste.
- **Une seule photo à la fois** : pyro-engine confirme une fumée sur 5 images
  successives d'une même caméra. Le serveur reçoit une photo isolée, d'où la
  catégorie « à vérifier ».

### Fumée : import automatique (Pyro-SDIS)

```bash
python import_smoke_datasets.py        # ~ 1,3 Go à télécharger depuis Hugging Face, une seule fois
python prepare_dataset.py data/raw/smoke data/smoke --group-by-folder
python train_image.py --task smoke --data data/smoke --size 320
```

Ce que fait le script :
- **Pyro-SDIS** (Pyronear, Apache-2.0) : images des caméras de détection de
  feux des SDIS français. Une image annotée (boîte YOLO) → `smoke`, une image
  sans annotation → `background`. Ces fonds sont des fausses alertes du système
  Pyronear (nuages, brume, contre-jour) : exactement ce qu'il faut apprendre à ignorer.
- Il range les images par caméra (`data/raw/smoke/<classe>/pyro_<partenaire>_<caméra>/`)
  et écrit `data/raw/smoke/SOURCES.md` avec la citation et le commit exact utilisé.
- Relancé, il remplace uniquement ses propres dossiers `pyro_*` : vos photos
  rangées ailleurs dans `background/` ou `smoke/` sont conservées.

Précautions :
- **`--group-by-folder` est indispensable.** Une caméra filme la même vue toute
  l'année : sans cette option, train et test contiendraient la même scène et
  le score serait faussement bon. Avec le regroupement par caméra (défaut), le
  test mesure le modèle sur des caméras jamais vues. `--group sequence` coupe
  plutôt chaque caméra en séquences (moins de 30 min d'écart) : plus souple,
  mais plus optimiste.
- La version 2.0 contient environ 10 700 fumées pour 1 600 fonds. Les poids de
  classe compensent, mais ajouter d'autres fonds (FIgLib avant l'ignition,
  paysages locaux) rendra le modèle plus robuste. `--max-per-class` limite le
  nombre d'images pour un entraînement rapide sur CPU.
- Fichiers déjà téléchargés : `--parquet <fichiers>` ; autre version : `--revision v1.0`.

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
