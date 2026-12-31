# Protocole du serveur multimédia

Deux liaisons, aucune en REST (contrainte du sujet) :

```
appli mobile / caméra ──WebSocket──▶ serveur multimédia ──TCP (lignes)──▶ serveur de centralisation Java
                       ◀── résultat ──                                        (puis MongoDB)
```

Le serveur multimédia ne parle **jamais** à l'API Node ni à MongoDB.

---

## 1. Clients → serveur multimédia (WebSocket, port 8765)

- Messages de contrôle : trames **texte** contenant un objet JSON avec un champ `type`.
- Média : une trame **binaire** brute (octets du fichier JPEG/PNG/WAV), envoyée
  **juste après** le message `analyze`. Pas de base64.
- Une connexion peut envoyer autant d'analyses qu'elle veut, l'une après l'autre.
  Chaque `analyze` reçoit exactement une réponse (`result` ou `error`).

### `hello` (obligatoire, premier message, sous 15 s)

```json
{"type": "hello", "client": "android-1.0", "token": "..."}
```

`token` n'est vérifié que si le serveur est lancé avec `MEDIA_TOKEN`. Réponse :

```json
{
  "type": "welcome", "server": "biowatcher-media", "version": "0.1.0", "protocol": 1,
  "tasks": {
    "smoke": {"available": true, "demo": false, "model_version": "20270312-1405-mobilenet_v3_small",
              "labels": ["background", "smoke"]},
    "fauna": {"available": true, "demo": false, "model_version": "...", "labels": ["background", "chevreuil", "..."],
              "regions": {"guyane": {"lat": [2.1, 5.8], "lon": [-54.65, -51.5], "country": "GUF", "demo": false,
                                     "model_version": "...-speciesnet-4.1",
                                     "labels": ["background", "jaguar", "tapir_terrestre", "..."]}}},
    "sound": {"available": false}
  },
  "max_bytes": 10485760
}
```

`demo: true` = faux modèle (serveur lancé avec `--demo`, tâche pas encore entraînée).

`regions` (faune seulement, si le serveur a un modèle régional) : une photo
dont `lat` / `lon` tombe dans le rectangle d'une région passe dans le modèle
de cette région. En Guyane, c'est SpeciesNet : ses labels sont des noms
français (`jaguar`, `agouti_dore`), ou un groupe quand l'espèce est douteuse
(`felides`, `genre_panthera`, `animal`). Sans position, ou hors
des régions, la photo passe dans le modèle par défaut (DeepFaune, métropole).
Si seul un modèle régional existe, la tâche vaut `available: false` hors de
sa région.
L'appli peut afficher « résultat de démonstration ».

Mauvais jeton ou premier message autre que `hello` : réponse `error`, puis fermeture (code 1008).

### `analyze` + trame binaire

```json
{
  "type": "analyze",
  "id": "photo-0042",
  "media": "image",
  "size": 183422,
  "tasks": ["fauna"],
  "source": "CAM-02",
  "author": "Marie Durand",
  "lat": 47.6431, "lon": 6.8627,
  "heading": 270,
  "taken_at": "2026-11-04T19:51:27+01:00"
}
```

| champ      | obligatoire | description |
|------------|-------------|-------------|
| `media`    | oui | `image` (JPEG, PNG, WEBP, BMP) ou `audio` (WAV PCM 8/16/24/32 bits, mono ou stéréo, toute fréquence, ≤ 120 s) |
| `size`     | oui | taille exacte de la trame binaire qui suit, en octets (≤ `max_bytes`) |
| `id`       | non | identifiant choisi par le client, renvoyé dans la réponse (sinon généré) |
| `tasks`    | non | sous-ensemble de `smoke`, `fauna` (images) ou `sound` (sons). Défaut : image → `smoke` + `fauna`, son → `sound` |
| `source`   | non | nom de la caméra / du micro / `mobile` (≤ 64 caractères) |
| `author`   | non | garde qui a pris la photo |
| `lat`,`lon`| non | position GPS (les deux ou aucun). Choisit aussi le modèle de faune : **à envoyer depuis la Guyane**, sinon c'est DeepFaune (faune d'Europe) qui répond |
| `heading`  | non | direction de visée de la caméra, en degrés (0-360) |
| `taken_at` | non | date de prise de vue ISO 8601 ; sinon la date de réception |

Puis, immédiatement, la trame binaire (sous 30 s).

Réponse :

```json
{
  "type": "result",
  "id": "photo-0042",
  "results": [
    {
      "task": "fauna",
      "status": "detected",
      "label": "chevreuil",
      "confidence": 0.92,
      "top": [{"label": "chevreuil", "confidence": 0.92}, {"label": "background", "confidence": 0.05},
              {"label": "sanglier", "confidence": 0.02}],
      "model_version": "20270312-1405-mobilenet_v3_small",
      "demo": false
    }
  ],
  "media_ref": "2026/11/04/3f2a....jpg",
  "media_annotated": "2026/11/04/3f2a....annotated.jpg",
  "forwarded": 1
}
```

`status` vaut :

| status        | signification | transmis au serveur central ? |
|---------------|---------------|-------------------------------|
| `detected`    | confiance ≥ seuil « sûr » (ex. chevreuil 92 %, fumée 88 %) | oui |
| `to_verify`   | entre les deux seuils (ex. lynx 55 %, fumée 40 %) : historique / à valider par un garde | oui |
| `nothing`     | rien de significatif (`label` = null) | non, et le média n'est pas conservé |
| `unavailable` | pas de modèle pour cette tâche | non |

Pour les sons, `offset_seconds` indique où commence, dans l'extrait, la fenêtre
où la détection est la plus forte.

Pour la fumée (Pyronear) et la faune (DeepFaune), analysées par un détecteur,
`box` donne la position de la fumée ou de l'animal : `[x1, y1, x2, y2]` en
fractions de la largeur et de la hauteur de la photo (de 0 à 1), par exemple
`[0.34, 0.40, 0.66, 0.60]`. L'appli peut l'encadrer. Absent si rien n'est
détecté. Le libellé `chat` est
toujours `to_verify`, car le modèle ne distingue pas le chat forestier du chat
domestique.

**Présence humaine** : quand la faune est analysée et que le détecteur voit
une personne, un résultat `"task": "human"` s'ajoute à la liste, avec
`label` = `humain`, `status` = `detected` (≥ 80 %) ou `to_verify` (≥ 60 %), et
`box`. Il n'apparaît que dans ce cas : `human` n'est ni dans `welcome`, ni une
valeur possible de `tasks`. Il est séparé de la faune, car une photo peut
montrer un animal et un humain. Un seul résultat par photo, même avec
plusieurs personnes. Le serveur signale une présence, pas une infraction :
promeneur, garde ou braconnier, c'est à l'API et au garde de juger. Ces photos
de personnes sont conservées (données personnelles) : prévoir qui y accède et
quand elles sont effacées. `MEDIA_HUMAN=0` désactive cette détection.

`media_ref` : chemin du média conservé (seulement si au moins une détection),
relatif au dossier de stockage partagé avec l'API. `forwarded` : nombre de
résultats mis en file pour le serveur central.

`media_annotated` : copie JPEG de la photo avec un cadre et une étiquette
(« jaguar 97 % », « fumée 62 % · à vérifier ») pour chaque détection qui a
une `box`, fumée, faune et humain ensemble. Rouge = `detected`, orange =
`to_verify`. Une détection minuscule (fumée lointaine) est aussi entourée
d'un cercle, avec une loupe (zoom de la zone) dans un coin. Rangée à côté de
l'original (`<id>.annotated.jpg`), qui reste intact. `null` pour un son, sans
boîte, ou si le serveur est lancé avec `MEDIA_ANNOTATE=0`.

### `ping` / `status`

```json
{"type": "ping"}     →  {"type": "pong"}
{"type": "status"}   →  {"type": "status", "clients": 2, "central": {"connected": true, "queued": 0, "sent": 41, ...}}
```

### Erreurs

```json
{"type": "error", "id": "photo-0042", "code": "bad_media", "message": "image illisible: format non reconnu"}
```

La connexion reste ouverte (sauf pendant le `hello`).

| code | cause |
|------|-------|
| `hello_required`, `unauthorized` | poignée de main ratée (connexion fermée) |
| `bad_json`, `bad_message`, `unknown_type` | message texte invalide |
| `missing_field`, `bad_field`, `bad_task`, `too_large` | champ de `analyze` invalide |
| `media_timeout`, `media_expected`, `size_mismatch` | trame binaire absente, en retard ou de mauvaise taille |
| `unexpected_binary` | trame binaire sans `analyze` juste avant |
| `bad_media` | fichier illisible ou format non pris en charge |

---

## 2. Serveur multimédia → serveur de centralisation (TCP, port 5000)

Commande existante du serveur Java (`ThreadServer.requestStoreAnalysis`, écrite directement dans MongoDB) :

```
STOREANALYSIS <type> <date> <valeur>
```

- `type` = la tâche : `smoke`, `fauna` ou `sound`, ou `human` (personne vue sur une photo)
- `date` = `yyyy-MM-ddTHH:mm:ss` (format de `LocalDateTime.parse`)
- `valeur` = JSON compact, ASCII, **sans aucun espace** (les espaces des textes deviennent `_`)

Exemple :

```
STOREANALYSIS fauna 2026-11-04T19:51:27 {"label":"chevreuil","confidence":0.92,"status":"detected","source":"CAM-02","author":"Marie_Durand","lat":47.6431,"lon":6.8627,"media":"2026/11/04/3f2a.jpg","request":"photo-0042","model":"20270312-1405-mobilenet_v3_small"}
```

Champs possibles de la valeur : `label`, `confidence`, `status`, `source`,
`author`, `lat`, `lon`, `heading`, `offset` (sons), `box` (fumée, faune et humain, position dans la photo), `media`,
`media_annotated` (copie avec les cadres dessinés, à afficher telle quelle), `request`,
`model`, `demo` (présent et `true` seulement pour un faux modèle). Les champs
inconnus sont omis.

Le serveur Java stocke cette valeur telle quelle dans `measures.value` (sans
module associé). **C'est à l'API / au front de la décoder** (`JSON.parse`) pour
créer les alertes, les observations et la galerie, et d'appliquer les règles
métier (période de chasse, coupe autorisée, espèce protégée...).

Comportement côté multimédia :
- une seule connexion TCP, gardée ouverte (le serveur Java ne met pas de
  délai d'inactivité sur les connexions sans clé de module) ;
- si le serveur central est arrêté, les résultats attendent dans une file
  (1000 par défaut, les plus anciens sont perdus au-delà) et partent à la
  reconnexion ; les mobiles ne sont jamais bloqués ;
- une réponse `ERR ...` n'est pas renvoyée (elle est journalisée).
