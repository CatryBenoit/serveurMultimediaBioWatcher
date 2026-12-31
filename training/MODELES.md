# Modèles les plus précis pour BioWatcher

Recherche faite le 2026-12-27. Objectif : la meilleure précision possible pour
la fumée, la faune (avec l'espèce) et les sons de forêt, sur le serveur actuel
(Python, ONNX Runtime, CPU).

## Périmètre : forêts françaises de métropole et de Guyane

Le projet ne surveille que deux types de forêt, très différents :

| | métropole (forêt tempérée européenne) | Guyane (forêt amazonienne) |
|---|---|---|
| **fumée** | Pyronear : entraîné sur les caméras des SDIS français, c'est son terrain | non testé : feux d'abattis et de savane, brume tropicale. À mesurer sur de vraies photos avant de lui faire confiance |
| **faune** | DeepFaune 1.5 (installé) | **SpeciesNet 4.1 avec `GUF` (installé)** : DeepFaune ne connaît pas la faune néotropicale. Le serveur choisit selon la position de la photo |
| **sons** | il faut une ambiance de forêt européenne (oiseaux d'Europe, pluie, vent, enregistrements locaux) | menaces : chasse, tronçonneuses, moteurs et pompes d'orpaillage illégal. Les ambiances tropicales (Belize, Vietnam) sont plus proches de la Guyane que de la métropole |

Les données vietnamiennes ne servent qu'à apprendre au modèle la détonation
plutôt que la forêt où elle a été enregistrée. Elles ne remplacent pas des
enregistrements des deux zones.

## En bref

| tâche | aujourd'hui | modèle recommandé | pourquoi | licence |
|---|---|---|---|---|
| **fumée** | **Pyronear YOLOv11s v8.3.0 intégré** (détecteur seul) | **Pyronear YOLOv11s**, puis le **modèle temporel Pyronear** si les caméras envoient des séries d'images | entraîné sur les caméras des SDIS français, voit les fumées lointaines en 1024 px | AGPL-3.0 (poids et modèle temporel) |
| **faune** | **DeepFaune v1.5 intégré** (détecteur + classifieur) | **DeepFaune v1.5** | entraîné sur des centaines de milliers d'images de pièges photo françaises, 40 classes dont chevreuil, sanglier, renard, lynx, chat | CC BY-SA 4.0 (v1.5) |
| **faune de Guyane** | **SpeciesNet 4.1 intégré** (MegaDetector v5 + classifieur + règles, pays `GUF`) | **SpeciesNet** (Google) | 2 509 classes dont 430 possibles en Guyane, entraîné sur 65 M d'images | Apache-2.0 (code et poids), MegaDetector MIT |
| **sons : tir, tronçonneuse, moteur** | SoundCNN réentraîné avec les tirs du Vietnam (27/12/2026 : 0,2 % de fausses alertes sur une forêt inconnue au lieu de 28 %) | **encodeur CLAP figé + régression logistique** (déjà en tête du banc d'essai : F1 0,997) ; essayer aussi **BEATs** | les modèles pré-entraînés sur AudioSet écrasent les petits CNN quand on a peu de données | CLAP : Apache-2.0 (à vérifier pour le checkpoint choisi) |
| **sons : oiseaux et animaux** (chouette hulotte…) | absent | **BirdNET v2.4** (6 522 espèces) ou **Perch 2.0** (Google DeepMind) | modèles de référence en bioacoustique, prêts à l'emploi, la chouette hulotte est connue | BirdNET v2.4 : CC BY-NC-SA 4.0 ; BirdNET v3.0 : CC BY-SA 4.0 ; Perch : à vérifier |

**Idée principale** : pour être vraiment précis, il ne faut plus un seul petit
réseau par tâche entraîné de zéro, mais des **modèles spécialisés
pré-entraînés** sur des millions d'exemples, éventuellement affinés sur nos
données. Le serveur doit pour cela savoir lancer un **détecteur** (boîtes)
suivi d'un classifieur, pas seulement un classifieur ONNX (voir la dernière section).

---

## 1. Fumée

### ✅ Intégré : Pyronear YOLOv11s
- [pyronear/yolov11s](https://huggingface.co/pyronear/yolov11s) : détecteur
  YOLOv11s à une classe (fumée), export ONNX `onnx_cpu.tar.gz` fourni. Chaque
  version est un tag git ; la v8.3.0 (« Tenacious Tiger ») est celle
  qu'utilise par défaut le logiciel des caméras Pyronear (pyro-engine).
  Installation : `python import_pyronear.py` (voir [README.md](README.md)).
- **Licence AGPL-3.0** (vérifiée le 2026-12-27 ; elle était annoncée
  Apache-2.0 auparavant) : les poids viennent d'un entraînement Ultralytics.
  Utiliser le modèle dans un service oblige à publier le code source
  correspondant à ses utilisateurs. Le dépôt BioWatcher est public, ce qui
  satisfait cette obligation tant qu'il le reste.
- Autres versions : [yolo11s_sensitive-detector](https://huggingface.co/pyronear/yolo11s_sensitive-detector)
  (plus sensible), `yolo11s_rapid-raccoon_v8.1.0`, `yolo11s_quick-quokka_v8.0.0` ;
  [colorful-chameleon v3.0.0](https://huggingface.co/pyronear/yolo11s_colorful-chameleon_v3.0.0)
  est désormais réservée aux membres.
- Entraîné par Pyronear sur ses caméras françaises, donc les mêmes vues que
  Pyro-SDIS. C'est le plus proche de notre cas, sans aucun entraînement.
- **Un détecteur bat un classifieur** pour la fumée : une fumée lointaine fait
  quelques dizaines de pixels. Réduite en 224 × 224 pour un classifieur, elle
  disparaît ; un détecteur en 640–1024 px la garde.
- Repère publié : avec YOLOv11x entraîné sur D-Fire + Pyro-SDIS, précision 0,94
  et rappel 0,92 ([MDPI Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/19/3315)).
  Ces chiffres dépendent du protocole et ne se comparent pas directement.

### Pour aller plus loin : le modèle temporel Pyronear
- [pyronear/temporal-model](https://huggingface.co/pyronear/temporal-model) :
  YOLO propose des boîtes, les boîtes sont suivies d'image en image, puis un
  ViT DINOv2 + transformer décide s'il s'agit de fumée. Il donne une
  probabilité calibrée.
- Sur le benchmark PyroNear-2025, l'approche séquentielle fait passer le rappel
  de 0,775 à 0,853 à précision égale ([arXiv 2402.05349](https://arxiv.org/abs/2402.05349)) :
  une fumée qui grossit se distingue mieux d'un nuage.
- Licence **AGPL-3.0**, à cause d'Ultralytics. Pyronear prévoit de passer en Apache-2.0.
- Nécessite que les caméras envoient plusieurs images successives (le protocole actuel n'en envoie qu'une).

### Affiner sur nos données
Repartir des poids Pyronear et les affiner sur Pyro-SDIS + FIgLib + nos
caméras. Le seuil se règle ensuite avec `evaluate.py`. Attention : **le code
d'entraînement Ultralytics est sous licence AGPL-3.0**.

Option sans détecteur : `train_image.py --arch efficientnet_b0 --size 320` sur
Pyro-SDIS. C'est plus simple, mais moins bon sur les fumées lointaines.

---

## 2. Faune (et quelle espèce)

### Recommandé : DeepFaune v1.4
- Projet du CNRS, entraîné sur des centaines de milliers d'images de pièges
  photo **françaises** (plus de 50 partenaires : OFB, parcs, fédérations de chasse…).
- 36 classes, dont **chevreuil (roe deer), sanglier (wild boar), renard (fox),
  lynx, chat (cat)**, et aussi blaireau, cerf, chamois, loup, écureuil,
  mustélidés, oiseau… plus humain, véhicule et image vide.
  Cela donne **beaucoup plus d'espèces** que nos 5 classes, sans rien entraîner.
- Fonctionnement en deux étapes : un détecteur trouve les animaux, puis le classifieur nomme l'espèce de chaque animal recadré.
- Liens : [site](https://www.deepfaune.cnrs.fr/en), [code et poids](https://plmlab.math.cnrs.fr/deepfaune/software),
  [poids v1.4 sur Hugging Face](https://huggingface.co/Addax-Data-Science/Deepfaune_v1.4),
  [article (Rigoudy et al. 2023)](https://link.springer.com/article/10.1007/s10344-023-01742-7).
- Licence : code CeCILL, poids **CC BY-SA 4.0** depuis la v1.5 (CC BY-NC-SA
  jusqu'à la v1.3). À citer dans le rapport.
- **Métropole seulement** : DeepFaune ne connaît que la faune européenne. En
  Guyane, un jaguar ou un tapir serait rangé dans la classe européenne la plus
  proche (lynx, chat, sanglier…). Voir SpeciesNet ci-dessous.
- **Limite : pas de « chat forestier » séparé** du chat domestique (classe `cat`).
  Proposition : `cat` → statut `to_verify` avec le libellé « chat (forestier ?) », validé par un garde.
  Les validations des gardes serviront ensuite à entraîner une petite tête dédiée.

### Pour la Guyane : SpeciesNet (Google)
- [google/cameratrapai](https://github.com/google/cameratrapai) : MegaDetector
  détecte, puis un classifieur EfficientNet V2 M (480 × 480 px) donne l'espèce
  parmi 2 509 classes (v4.1). Entraîné sur 65 M d'images. Code **et poids**
  Apache-2.0 (vérifié sur Kaggle le 27/12/2026). **Intégré** :
  `training/export_speciesnet.py` exporte les deux réseaux en ONNX (voir
  training/README.md).
- **Couvre la faune guyanaise** (vérifié dans `speciesnet_labels_4.1.txt`) :
  jaguar, puma, ocelot, tapir terrestre, pécari à lèvres blanches et pécari à
  collier, agouti, paca, daguet rouge, tamanoir, tatou géant…
- Le filtre géographique (geofence) prend un code pays ISO à 3 lettres. **La
  Guyane a son propre code, `GUF`** ; `FRA` appliquerait les règles de la
  métropole. Le serveur reçoit `lat` / `lon` avec chaque photo : il choisit
  DeepFaune en métropole et SpeciesNet (`GUF`) en Guyane (`models/fauna-guyane/`).
- En métropole, le code `FRA` écarterait les espèces impossibles (un
  kangourou), mais DeepFaune y reste plus précis : le script n'exporte que `GUF`.
- Modèle mondial : il est moins spécialisé que DeepFaune sur la faune française.
  Une étude britannique de 2026 montre qu'en Europe, un affinage régional reste
  utile ([arXiv 2610.32573](https://arxiv.org/pdf/2610.32573)).

### À éviter seul : BioCLIP 2
[BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) (MIT) fonctionne sans
entraînement, mais n'obtient que 53,9 % sur les pièges photo. Il reste utile
comme **encodeur figé + tête** si l'on veut entraîner nous-mêmes.

---

## 3. Sons de la forêt

### Événements : tir, tronçonneuse, moteur
Notre banc d'essai ([RESULTATS_SONS.md](benchmark/RESULTATS_SONS.md)) a déjà tranché :

| modèle | F1 macro | latence 5 s (CPU) |
|---|---|---|
| **CLAP figé + régression logistique** | **0,997** | 257 ms |
| AST + régression | 0,983 | 1 928 ms |
| PANNs + régression | 0,959 | 172 ms |
| SoundCNN (en production aujourd'hui) | 0,715 | 11 ms |

- Recommandé : **CLAP + tête**, comme le conclut déjà `benchmark/README.md`.
- **À corriger d'abord** : ces modèles reconnaissent la forêt du Belize au lieu
  de la détonation (biais de 96 %). Il faut des tirs d'autres origines et des
  fonds Katsis, puis relancer le banc (voir [DATASETS.md](DATASETS.md)). Le
  plus utile : les **tirs du Vietnam** (CC BY 4.0, autre forêt tropicale)
  pour `coup_de_feu` et **RFCx Frugal AI** (CC BY-NC, accès à demander) pour
  `tronconneuse`.
- **Sans entraînement, pour comparer** : des modèles déjà entraînés sur
  AudioSet (527 classes, dont « Chainsaw », « Gunshot, gunfire », « Engine »)
  reconnaissent ces sons d'emblée. Les plus légers : **EfficientAT mn10_as**
  (MIT, 4,9 M de paramètres, mAP 0,471), **PANNs CNN14** (MIT, déjà dans le
  banc) et **YAMNet** (Apache-2.0, version ONNX sur
  [audiomagic/yamnet-onnx](https://huggingface.co/audiomagic/yamnet-onnx)).
  Ils servent de référence, ou de détecteur de secours tant que nos données
  sont trop peu nombreuses. Ils attendent du 16 ou 32 kHz, pas du 8 kHz.
- À tester ensuite : **BEATs** (98,1 % sur ESC-50, le meilleur score publié
  pour un modèle ouvert de cette famille), et l'**affinage complet** de CLAP
  plutôt qu'un encodeur figé.

### Oiseaux et autres animaux : BirdNET ou Perch
- **BirdNET v2.4** : 6 522 espèces, la chouette hulotte (*Strix aluco*) et les
  oiseaux forestiers européens, plus une version ONNX prête à l'emploi
  ([tphakala/BirdNET-v2.4](https://huggingface.co/tphakala/BirdNET-v2.4)).
  Licence CC BY-NC-SA 4.0. La v3.0 couvre 11 560 espèces, en CC BY-SA 4.0
  ([tphakala/BirdNET-v3.0-Models](https://huggingface.co/tphakala/BirdNET-v3.0-Models)).
- **Perch 2.0** (Google DeepMind, 2025) : état de l'art sur les benchmarks
  BirdSet et BEANS, et couvre d'autres animaux que les oiseaux
  ([arXiv 2508.04665](https://arxiv.org/abs/2508.04665)). Il sert aussi
  d'encodeur pour entraîner une tête sur nos propres sons.
- Les modèles d'oiseaux attendent du **48 kHz** (BirdNET) ou du 32 kHz (Perch).
  Les téléphones enregistrent en 44,1/48 kHz : c'est bon. En revanche, il ne
  faut pas les nourrir avec du son ramené à 8 kHz. Le serveur rééchantillonne
  déjà selon `meta.json`.

---

## Ce qu'il faut changer dans le serveur

Aujourd'hui, `mediaserver/models.py` charge **un classifieur ONNX par tâche** :
une image ou un spectrogramme log-mel en entrée, des logits en sortie. Pour les
modèles ci-dessus, il faudrait :

1. **Un type « détecteur »** (fumée, faune) : redimensionnement avec bandes
   (letterbox) en 640–1024 px, sortie YOLO, suppression des boîtes en double
   (NMS). Le score de la tâche devient la confiance de la meilleure boîte, et
   la boîte peut être envoyée au serveur central.
2. **Un pipeline en deux étapes** pour la faune : détecteur, puis recadrage,
   puis classifieur d'espèce. Les classes DeepFaune sont traduites en libellés
   français dans `meta.json`.
3. **Un prétraitement audio par modèle** : CLAP (48 kHz), BirdNET (48 kHz,
   fenêtres de 3 s), Perch (32 kHz, 5 s) n'utilisent pas le log-mel 8 kHz actuel.
4. **Plusieurs modèles audio** à la fois : un pour les événements, un pour les
   oiseaux. Par exemple une tâche `bird` à côté de `sound`, ce qui demande de
   prévenir l'API et le serveur Java.

La latence sur CPU augmente : de quelques centaines de millisecondes à environ
1 à 2 s par média pour les plus gros modèles, à mesurer. C'est acceptable pour
un serveur qui reçoit des photos de pièges et des extraits sonores, pas du flux vidéo.

## Ordre conseillé

1. **Fumée : Pyronear YOLOv11s.** C'est le gain le plus rapide (modèle prêt,
   Apache-2.0, données françaises) et il oblige à ajouter le type « détecteur ».
2. **Faune : DeepFaune.** ✅ Intégré : `training/export_deepfaune.py` et le pipeline
   `detect_classify` du serveur (voir training/README.md).
3. **Sons : corriger le biais des données, puis passer à CLAP + tête.**
4. **Oiseaux : BirdNET**, dans une nouvelle tâche.
