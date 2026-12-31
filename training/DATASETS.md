# Jeux de données recommandés pour BioWatcher

Recherche faite le 2026-12-27. **Vérifier la licence de chaque jeu avant usage**
(plusieurs sont non commerciaux) et la citer dans le rapport.

**Périmètre : forêts françaises de métropole et de Guyane seulement.** Les
jeux d'autres régions (Belize, Vietnam, iNaturalist mondial…) ne servent que
d'appoint : à apprendre un son ou une forme, pas une forêt. Ce qui compte le
plus, ce sont des données des deux zones, et surtout de vos propres capteurs.

État actuel du projet :
- `sound` : réentraîné le 27/12/2026 (ESC-50 + tirs du Vietnam et du Belize).
  `moteur` et `tronconneuse` n'ont toujours que 40 extraits chacun, et aucune
  ambiance ne vient de France : à compléter en priorité.
- `smoke` : modèle Pyronear installé (caméras françaises de métropole).
- `fauna` : DeepFaune installé (faune européenne, métropole). Rien pour la Guyane.

### Données propres à la Guyane (recherche du 2026-12-27)
- **Faune** :
  - [Amazonia Camtrap](https://ueaeprints.uea.ac.uk/id/eprint/91446) (revue
    *Ecology*, CC BY) : 154 123 observations de 317 espèces dans 8 pays
    amazoniens, Guyane comprise. Ce sont des relevés ; les photos ne semblent
    pas publiques.
  - [Densités de mammifères en Guyane](https://datadryad.org/dataset/doi:10.5061/dryad.fttdz091v)
    (Dryad, 2022-2023, un site, avec jaguar et ocelot) : les métadonnées des
    photos sont publiées, la mise à disposition des photos est à vérifier.
  - Pour classer sans entraîner : SpeciesNet avec le code pays `GUF` (voir MODELES.md).
- **Sons** : aucun jeu public guyanais trouvé. Le CNRS enregistre en continu
  à la station des Nouragues ([programme ECOACOUSTICS](https://ear.cnrs.fr/dbnouragues/)) :
  à contacter pour des ambiances. RFCx Frugal AI (tronçonneuses d'Amérique du
  Sud) est le plus proche pour `tronconneuse`. Aucun jeu public ne couvre les
  moteurs et pompes d'orpaillage : à enregistrer avec l'ONF, l'OFB ou le Parc
  amazonien.
- **Fumée** : aucun jeu guyanais trouvé.

---

## 1. Fumée (`data/raw/smoke/{smoke,background}`)

| jeu | contenu | licence | intérêt |
|---|---|---|---|
| **Pyro-SDIS** (Pyronear) — [Hugging Face](https://huggingface.co/datasets/pyronear/pyro-sdis), [data.gouv.fr](https://www.data.gouv.fr/datasets/679123b6ef0f97629ae0d5e1) | v2.0 : 12 378 images de caméras fixes des SDIS français (10 744 avec fumée, 1 634 fausses alertes sans fumée), boîtes YOLO ; v1.0 : 33 636 images | Apache-2.0 | **Priorité 1.** Paysages français, caméras fixes en hauteur = cas d'usage BioWatcher. Image avec boîte → `smoke`, sans boîte → `background`. **Import automatique : `python import_smoke_datasets.py`** (voir README). |
| **FIgLib / HPWREN** — [hpwren.ucsd.edu/FIgLib](https://www.hpwren.ucsd.edu/FIgLib/), [article](https://arxiv.org/abs/2112.08598) | ~25 000 images, 315 séquences : 40 min avant / 40 min après l'ignition | crédit obligatoire « http://hpwren.ucsd.edu/ » | Excellent pour `background` difficile (nuages, brume, contre-jour) : les images *avant* l'ignition sont les mêmes vues sans fumée. Ranger une séquence par dossier + `--group-by-folder`. |
| **D-Fire** — [github.com/gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset) | 21 000+ images, boîtes `fire` / `smoke` | à vérifier dans le fichier LICENSE du dépôt (les miroirs disent CC0 ou CC BY 4.0) | Complément varié (scènes rapprochées, urbaines). Moins représentatif des caméras forestières. |
| Pyronear-2025 — [arXiv 2402.05349](https://arxiv.org/abs/2402.05349) | benchmark de détection précoce | voir l'article | Pour comparer vos résultats à l'état de l'art. |

Conseil : Pyro-SDIS + FIgLib donnent beaucoup de fumées *lointaines* → essayer `--size 320`.

---

## 2. Faune (`data/raw/fauna/<espèce>`)

Espèces visées : chevreuil, sanglier, renard, lynx, chat forestier + `background`.

| source | contenu | licence | intérêt |
|---|---|---|---|
| **iNaturalist Open Data (AWS)** — [registry.opendata.aws/inaturalist-open-data](https://registry.opendata.aws/inaturalist-open-data), [README](https://raw.githubusercontent.com/inaturalist/inaturalist-open-data/main/README.md) | bucket S3 public `inaturalist-open-data` + CSV `observations` / `photos` / `taxa` | par photo : CC0, CC BY, CC BY-NC… (filtrer) | **Priorité 1** pour le volume. Filtrer par taxon : *Capreolus capreolus*, *Sus scrofa*, *Vulpes vulpes*, *Lynx lynx*, *Felis silvestris*, et par licence. Photos « naturalistes », pas de pièges photo : à compléter. |
| **GBIF – jeux de pièges photo européens** (Agouti / INBO) — ex. [INBO Leuven (chevreuil, sanglier)](https://www.vlaanderen.be/inbo/en-GB/datasets/gmu8-leuven-camera-trap-observations-in-natural-habitats-south-of-leuven-belgium/detail), [Peneda-Gerês](https://www.gbif.org/dataset/88228250-e465-494e-858e-3bc327de01d7) | vraies images de pièges photo, jour + infrarouge nuit | souvent CC0 / CC BY | Proche des images de production. Vérifier que les médias sont téléchargeables (parfois seulement les observations). |
| **Snapshot Europe 2021-2022** — [ab.mpg.de/snapshot-europe](https://www.ab.mpg.de/snapshot-europe/), [annonce](https://www.mpg.de/27069395/100-000-observations-of-mammals-and-birds-published) | ~100 000 observations, protocole standardisé dans toute l'Europe (sanglier, renard…) | open access (à vérifier) | À surveiller : le jeu européen le plus adapté ; l'accès aux images n'est pas confirmé. |
| **DeepFaune** (CNRS) — [deepfaune.cnrs.fr](https://www.deepfaune.cnrs.fr/en), [logiciel](https://plmlab.math.cnrs.fr/deepfaune/software) | pas d'images publiques, mais **modèle** entraîné sur ~350 000 images de faune française (chevreuil, sanglier, renard, lynx, chat…) | code CeCILL, poids CC BY-NC-SA 4.0 (non commercial) | Utile comme **référence de comparaison** dans le rapport et pour **pré-annoter** vos propres photos. Pas de classe « chat forestier » distincte. |
| **LILA BC** — [source.coop/agentmorris/lila-wildlife](https://source.coop/agentmorris/lila-wildlife) | des millions d'images de pièges photo (surtout hors Europe) | variées, souvent permissives | Surtout pour `background` : beaucoup d'images **vides** (vent, branches, nuit vide) annotées. |

Astuces :
- Passer **MegaDetector** sur les images de pièges photo pour séparer automatiquement
  vides (→ `background`) et animaux, et recadrer l'animal.
- Lynx et chat forestier sont rares : viser 100–200 images minimum, accepter des
  photos iNaturalist, et regarder le rappel par classe dans `evaluate.py`.
- Une rafale = un dossier, puis `prepare_dataset.py --group-by-folder`.

---

## 3. Sons (`data/raw/sound/<classe>`) — compléter l'existant

| jeu | contenu | licence | intérêt |
|---|---|---|---|
| **FSC22** (Forest Sound Classification) — [IEEE DataPort, doi:10.21227/40ds-0z76](https://dx.doi.org/10.21227/40ds-0z76), [article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9966992/) | 2 025 extraits de 5 s, 27 classes de sons de forêt × 75, 44,1 kHz | article CC BY 4.0 ; licence du jeu à vérifier sur DataPort (compte IEEE requis) | Pensé pour la surveillance forestière : hache, générateur, pluie, vent, oiseaux, loup… 75 clips par classe seulement (vérifier dans `Metadata.csv` les classes tronçonneuse / tir / moteur). Même format 5 s que le modèle. |
| **Tirs du Vietnam** (parc national de Chu Mom Ray) — [zenodo.org/records/13893977](https://zenodo.org/records/13893977) (Vu et al. 2024, Ecological Indicators) | coups de feu annotés à la main + bruits de forêt tropicale enregistrés au smartphone, `clipsforzenodo.zip` (378 Mo) ; contient aussi une copie des clips Belize | **CC BY 4.0**, accès libre sans compte | **Priorité 1 pour `coup_de_feu`.** Une deuxième forêt, d'autres armes et d'autres micros : c'est la correction directe du biais « Belize = tir ». Grouper par site d'enregistrement, et ne pas compter deux fois les clips Belize déjà importés. |
| **RFCx Frugal AI** (Rainforest Connection) — [huggingface.co/datasets/rfcx/frugalai](https://huggingface.co/datasets/rfcx/frugalai) | extraits de 3 s « tronçonneuse » / « environnement » captés par les boîtiers Guardian anti-déforestation (Amérique du Sud, Asie du Sud-Est), 9 fichiers parquet | **CC BY-NC 4.0** (non commercial) ; accès après connexion à Hugging Face et acceptation des conditions (partage de ses coordonnées) | **Priorité 1 pour `tronconneuse`.** C'est le seul gros jeu public de tronçonneuses en forêt réelle, à distance, avec du bruit. L'accès doit être demandé par vous, avec votre compte. |
| **FSD50K** — [zenodo.org/records/4060432](https://zenodo.org/records/4060432) | 51 197 clips Freesound, 200 classes AudioSet. Vérifié dans `vocabulary.csv` : `Gunshot_and_gunfire` 482 clips, `Engine` 1 408, `Motorcycle` 250, `Power_tool` 214, `Sawing` 173, **pas de classe tronçonneuse** | jeu CC BY 4.0, clips CC0 / CC BY / CC BY-NC (voir métadonnées) | Bon pour `moteur` et des **tirs hors forêt**. Lourd : ~30 Go en archive découpée (tous les morceaux sont nécessaires). Alternative : télécharger seulement les clips utiles par l'API Freesound (clé gratuite). |
| **UrbanSound8K** | `gun_shot` (~370), `engine_idling` (~1 000) | CC BY-NC 3.0 | Coups de feu d'autres origines. Attention : ambiance urbaine, à mélanger avec du fond forestier (déjà fait par `mix_background`). |
| **xeno-canto** (API v3) — [xeno-canto.org](https://xeno-canto.org/species/strix-aluco), [doc API](https://www.xeno-canto.org/explore/api) | ~3 000 enregistrements de chouette hulotte (*Strix aluco*) + tous les oiseaux forestiers européens | CC par enregistrement (filtrer) | Pour `chouette_hulotte` et d'autres espèces, et pour un `background` d'oiseaux européens. Clé API gratuite (compte avec e-mail vérifié), à ne pas publier dans le dépôt. |
| **Enregistrements locaux** au téléphone / AudioMoth | ambiance de la forêt surveillée | les vôtres | Indispensable pour un `background` réaliste et pour mesurer le biais. |

Rappels : tout ramener à 8 kHz (`--sample-rate 8000`), garder un groupe par
enregistrement d'origine (`--group-by-folder`) et mettre à jour `SOURCES.md`.

---

## Par où commencer

1. **Fumée** : le modèle Pyronear est installé (`import_pyronear.py`). Pyro-SDIS + séquences FIgLib serviront à l'affiner et à choisir les seuils.
2. **Sons** : tirs du Vietnam (libre, CC BY) pour `coup_de_feu`, RFCx Frugal AI pour `tronconneuse` (accès à demander), FSD50K pour `moteur`.
3. **Faune** : iNaturalist (AWS) pour les 5 espèces + images vides LILA / GBIF pour `background`, comparé à DeepFaune.
