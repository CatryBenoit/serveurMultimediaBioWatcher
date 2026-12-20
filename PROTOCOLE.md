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
    "fauna": {"available": true, "demo": false, "model_version": "...", "labels": ["background", "chevreuil", "..."]},
    "sound": {"available": false}
  },
  "max_bytes": 10485760
}
```

`demo: true` = faux modèle (serveur lancé avec `--demo`, tâche pas encore entraînée).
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
| `lat`,`lon`| non | position GPS (les deux ou aucun) |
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

`media_ref` : chemin du média conservé (seulement si au moins une détection),
relatif au dossier de stockage partagé avec l'API. `forwarded` : nombre de
résultats mis en file pour le serveur central.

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

- `type` = la tâche : `smoke`, `fauna` ou `sound`
- `date` = `yyyy-MM-ddTHH:mm:ss` (format de `LocalDateTime.parse`)
- `valeur` = JSON compact, ASCII, **sans aucun espace** (les espaces des textes deviennent `_`)

Exemple :

```
STOREANALYSIS fauna 2026-11-04T19:51:27 {"label":"chevreuil","confidence":0.92,"status":"detected","source":"CAM-02","author":"Marie_Durand","lat":47.6431,"lon":6.8627,"media":"2026/11/04/3f2a.jpg","request":"photo-0042","model":"20270312-1405-mobilenet_v3_small"}
```

Champs possibles de la valeur : `label`, `confidence`, `status`, `source`,
`author`, `lat`, `lon`, `heading`, `offset` (sons), `media`, `request`,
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
