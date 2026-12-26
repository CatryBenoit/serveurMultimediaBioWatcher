# language: fr

Fonctionnalité: Analyse des photos et des sons par le serveur multimédia
  En tant que garde forestier
  Je veux que mes photos et mes sons soient analysés de façon fiable, même en cas de problème
  Afin de recevoir un résultat ou une erreur claire et de ne perdre aucune détection

  Contexte:
    Étant donné que le serveur d'analyse multimédia est disponible
    Et que le garde "Marie Durand" est connecté au serveur d'analyse avec l'application mobile

  Scénario: Serveur de centralisation arrêté pendant une analyse
    Étant donné que le serveur de centralisation est arrêté
    Quand le garde envoie une photo sur laquelle le modèle reconnaît un "chevreuil" avec une confiance de 92 %
    Alors l'espèce "chevreuil" s'affiche sur son téléphone
    Et la détection est mise en attente sur le serveur d'analyse
    Quand le serveur de centralisation redémarre
    Alors la détection "chevreuil" lui est transmise avec la date de prise de vue d'origine

  Plan du scénario: Fichier refusé
    Quand le garde envoie <fichier>
    Alors un message d'erreur indique "<erreur>"
    Et aucune détection n'est enregistrée
    Et le fichier n'est pas conservé
    Et le garde peut envoyer une autre photo sans se reconnecter

    Exemples:
      | fichier                | erreur             |
      | une photo illisible    | fichier illisible  |
      | une photo de 15 Mo     | fichier trop lourd |
      | une photo reçue coupée | fichier incomplet  |

  Scénario: Accès refusé sans jeton valide
    Étant donné que le serveur d'analyse exige un jeton d'accès
    Quand une application se connecte avec un jeton invalide
    Alors la connexion est refusée avec le message "jeton invalide"
    Et aucun média de cette application n'est analysé

  Scénario: Modèle de détection de fumée non installé
    Étant donné que le modèle de détection de fumée n'est pas installé
    Et que le modèle de reconnaissance des animaux est installé
    Quand le garde envoie une photo sur laquelle le modèle reconnaît un "chevreuil" avec une confiance de 92 %
    Alors l'espèce "chevreuil" s'affiche sur son téléphone
    Et la détection de fumée est indiquée comme "indisponible"
    Et seule la détection "chevreuil" est transmise au serveur de centralisation

  Scénario: Fumée et animal sur la même photo
    Quand le garde envoie une photo
    Et le modèle détecte de la fumée avec une confiance de 88 %
    Et le modèle reconnaît un "chevreuil" avec une confiance de 92 %
    Alors une détection "fumée" et une détection "chevreuil" sont enregistrées
    Et les deux détections sont liées à la même image

  Scénario: Envois simultanés
    Étant donné que le garde "Paul Martin" est aussi connecté au serveur d'analyse
    Quand "Marie Durand" envoie une photo de "chevreuil" et "Paul Martin" une photo de "sanglier" au même moment
    Alors "Marie Durand" reçoit le résultat "chevreuil"
    Et "Paul Martin" reçoit le résultat "sanglier"
    Et chaque détection est enregistrée avec le nom du garde qui a pris la photo

  Plan du scénario: Son anormal reconnu et transmis
    Étant donné un module audio "MIC-03" installé dans la zone "Vallon des Sources"
    Quand le module "MIC-03" envoie un extrait sonore
    Et le modèle reconnaît un son de type "<type de son>" avec une confiance de <confiance> %
    Alors le son "<type de son>" est transmis au serveur de centralisation avec le statut "détecté"
    Et la détection contient l'extrait sonore, l'heure et le nom du module "MIC-03"

    Exemples:
      | type de son        | confiance |
      | coup de feu        | 90        |
      | tronçonneuse       | 85        |
      | moteur de véhicule | 80        |

  Scénario: Cri d'oiseau reconnu et transmis
    Étant donné un module audio "MIC-03" installé dans la zone "Vallon des Sources"
    Quand le module "MIC-03" envoie un extrait sonore
    Et le modèle reconnaît un son de type "chouette hulotte" avec une confiance de 85 %
    Alors le son "chouette hulotte" est transmis au serveur de centralisation avec le statut "détecté"
    Et la détection contient l'extrait sonore, l'heure et le nom du module "MIC-03"

  Scénario: Fumée reconnue et transmise
    Étant donné une caméra "CAM-01" orientée à 270 degrés
    Quand la caméra "CAM-01" envoie une photo
    Et le modèle détecte de la fumée avec une confiance de 88 %
    Alors la fumée est transmise au serveur de centralisation avec le statut "détecté"
    Et la détection contient l'image, l'heure, le nom de la caméra "CAM-01" et la direction de visée de 270 degrés
