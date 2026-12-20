# Serveur d'analyse multimédia BioWatcher

Il reçoit des photos et des extraits sonores envoyés par l'application mobile
(ou par les caméras et micros). Il les analyse avec des modèles d'IA : fumée,
espèce animale, sons anormaux. Il répond tout de suite au téléphone et
transmet les détections au **serveur de centralisation Java**, qui les
enregistre en base.

```
appli mobile ──WebSocket :8765──▶ serveur/ (Python) ──TCP :5000 STOREANALYSIS──▶ TCP-Server-BioWatcher (Java) ──▶ MongoDB
                                       ▲
                       models/*.onnx  │  produits par training/
```

Respect des contraintes du sujet :
- pas de REST : WebSocket côté mobiles, TCP brut côté serveur central ;
- au moins un client mobile (Android ou iOS), qui reçoit le résultat ;
- les résultats repartent **uniquement** vers le serveur de centralisation
  (`STOREANALYSIS`), jamais vers l'API ni vers MongoDB.

## Contenu

```
Serveurmultimedia/
├── PROTOCOLE.md            messages WebSocket + format envoyé au serveur Java  ← pour l'appli mobile et l'API
├── docker-compose.yml
├── .gitlab-ci.yml          tests + vérification du training + image Docker
├── serveur/
│   ├── mediaserver/
│   │   ├── server.py       WebSocket : hello, analyze, ping, status
│   │   ├── analysis.py     prétraitement -> modèle -> décision (seuils)
│   │   ├── preprocess.py   images et sons -> tableaux numpy (partagé avec training/)
│   │   ├── models.py       chargement des modèles ONNX, faux modèles de démo
│   │   ├── central.py      client TCP du serveur Java, file d'attente, reconnexion
│   │   ├── protocol.py     validation des messages
│   │   ├── storage.py      conservation des médias où quelque chose a été détecté
│   │   └── config.py       variables d'environnement, seuils
│   ├── models/             <tâche>/model.onnx + meta.json (écrits par training/)
│   ├── tests/              pytest (52 tests, dont bout en bout WebSocket -> faux serveur central)
│   ├── tools/client.py     simule l'appli mobile
│   ├── tools/fake_central.py  faux serveur Java pour développer seul
│   └── Dockerfile
└── training/               scripts d'entraînement (voir training/README.md)
```

## Démarrage rapide (sans modèle entraîné)

Les modèles ne sont pas encore entraînés. Le mode `--demo` les remplace par de
faux modèles déterministes : la même photo donne toujours la même réponse. On
peut ainsi développer l'appli mobile et tester toute la chaîne dès maintenant.

```bash
cd serveur
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

Terminal 1, faux serveur central (ou le vrai serveur Java sur le port 5000) :

```bash
python tools/fake_central.py 5000
```

Terminal 2, serveur multimédia :

```bash
python -m mediaserver --demo
```

Terminal 3, simulation du téléphone :

```bash
python tools/client.py photo.jpg son.wav --source CAM-02 --author "Marie Durand" --lat 47.64 --lon 6.86
```

Avec Docker :

```bash
docker compose --profile dev up --build
```

## Configuration

Les options en ligne de commande (`python -m mediaserver --help`) remplacent les
variables d'environnement :

| variable | défaut | rôle |
|----------|--------|------|
| `MEDIA_HOST` / `MEDIA_PORT` | `0.0.0.0` / `8765` | écoute WebSocket |
| `MEDIA_TOKEN` | vide | jeton demandé dans `hello` (vide = pas de contrôle) |
| `MEDIA_MAX_BYTES` | 10 Mo | taille maximale d'un média |
| `CENTRAL_HOST` / `CENTRAL_PORT` | `127.0.0.1` / `5000` | serveur de centralisation Java |
| `CENTRAL_ENABLED` | `1` | `0` = ne rien transmettre (tests) |
| `CENTRAL_QUEUE_SIZE` | `1000` | résultats gardés si le serveur central est arrêté |
| `MEDIA_MODELS_DIR` | `models` | dossier des modèles |
| `MEDIA_STORAGE_DIR` | `storage` | médias conservés (à partager avec l'API) |
| `MEDIA_DEMO` | `0` | faux modèles pour les tâches non entraînées |
| `TZ` | `Europe/Paris` (Docker) | fuseau des dates envoyées ; doit être le même que celui du serveur Java |
| `MEDIA_SMOKE_REPORT` / `MEDIA_SMOKE_CONFIDENT` | `0.30` / `0.80` | seuils fumée |
| `MEDIA_FAUNA_REPORT` / `MEDIA_FAUNA_CONFIDENT` | `0.40` / `0.70` | seuils faune |
| `MEDIA_SOUND_REPORT` / `MEDIA_SOUND_CONFIDENT` | `0.40` / `0.75` | seuils sons |

Les seuils décident du statut de chaque résultat :
- en dessous de `REPORT` : `nothing`, rien n'est envoyé ni conservé ;
- au-dessus de `CONFIDENT` : `detected` ;
- entre les deux : `to_verify`.

Les valeurs par défaut suivent les scénarios d'acceptation : fumée 88 % →
alerte, fumée 40 % → historique, lynx 55 % → à vérifier. Une fois les modèles
entraînés, on les ajuste avec `training/evaluate.py`.

## Tests

```bash
cd serveur && python -m pytest -q
```

## Ce que doivent faire les autres parties

- **Appli mobile** : suivre [PROTOCOLE.md](PROTOCOLE.md), section 1. Elle
  envoie du JPEG pour les photos et du WAV pour les sons (format natif
  d'enregistrement PCM sur Android et iOS).
- **API / front** : les analyses arrivent dans `measures`, sans module, avec
  `type` = `smoke`, `fauna` ou `sound`. Leur `value` est un JSON à décoder
  (PROTOCOLE.md, section 2). Les règles d'alerte se codent côté API : niveau,
  période de chasse, coupe autorisée, espèce protégée, notifications. Pour
  afficher les images, l'API monte le même volume `media-storage` et sert
  `media`.
- **Serveur Java** : aucun changement nécessaire. Point d'attention : une date
  mal formée dans `STOREANALYSIS` fait planter le thread
  (`LocalDateTime.parse` non protégé). Le serveur multimédia envoie toujours
  une date valide, mais le README du serveur Java montre encore
  `STOREANALYSIS voltage 5`, sans date, alors que le code exige 4 champs.
