# language: fr

Fonctionnalité: Détection de sons anormaux en forêt
  En tant que garde forestier
  Je veux que les sons captés en forêt soient analysés automatiquement
  Afin de repérer le braconnage, les coupes illégales et les véhicules en zone interdite

  Contexte:
    Étant donné un module audio "MIC-03" installé dans la zone "Vallon des Sources"
    Et le serveur d'analyse multimédia est disponible

  Scénario: Son incertain à vérifier
    Quand le module "MIC-03" envoie un extrait sonore
    Et le modèle reconnaît un son de type "coup de feu" avec une confiance de 60 %
    Alors la détection est enregistrée avec le statut "à vérifier"
    Et l'extrait sonore est conservé pour être écouté par un garde

  Scénario: Bruit normal de la forêt
    Quand le module "MIC-03" envoie un extrait contenant seulement du vent et de la pluie
    Et le modèle ne reconnaît aucun son anormal
    Alors aucune détection n'est enregistrée
    Et l'extrait sonore n'est pas conservé
