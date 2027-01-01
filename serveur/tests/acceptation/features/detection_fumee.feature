
# language: fr

Fonctionnalité: Détection de départs de fumée à l'image
  En tant que garde forestier
  Je veux que la fumée soit repérée automatiquement sur les images des caméras
  Afin d'intervenir ou de prévenir les secours le plus tôt possible

  Contexte:
    Étant donné une caméra "CAM-01" installée sur le point haut "Tour de guet du Mont Rond"

  Scénario: Fumée de faible confiance
    Quand le modèle détecte de la fumée avec une confiance de 40 %
    Alors la détection est enregistrée avec le statut "à vérifier"
    Et l'image est conservée
