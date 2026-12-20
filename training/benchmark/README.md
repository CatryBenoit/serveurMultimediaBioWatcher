# Banc d'essai des modèles de sons

`bench_sound.py` compare plusieurs façons de classer nos sons : `background`,
`coup_de_feu`, `moteur`, `tronconneuse`. Les résultats chiffrés sont régénérés
à chaque lancement dans [RESULTATS_SONS.md](RESULTATS_SONS.md). Le détail par
pli est dans `results/*.json`.

```bash
cd training
pip install transformers scikit-learn panns_inference   # en plus de requirements.txt
# checkpoint PANNs officiel (Zenodo, 327 Mo) :
curl -L -o "data/pretrained/Cnn14_mAP=0.431.pth" "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
python benchmark/bench_sound.py                         # ~ 45 min sur CPU la première fois
python benchmark/bench_sound.py --only clap_probe soundcnn
```

Les modèles AST et CLAP se téléchargent depuis Hugging Face au premier
lancement (≈ 1 Go). Les embeddings sont ensuite gardés dans
`data/cache/embeddings/`, ce qui rend les lancements suivants beaucoup plus
rapides.

## Protocole

- **Validation croisée en 5 plis groupés et stratifiés.** Un même
  enregistrement d'origine (ESC-50) ou une même rafale de tirs (Katsis, le
  même tir capté par plusieurs micros) reste toujours du même côté. Sans
  cela, les scores seraient gonflés.
- **Tous les sons passent d'abord par 8 kHz**, comme en production. Aucun
  modèle ne peut s'appuyer sur la qualité d'enregistrement.
- **Métriques** :
  - F1 macro (une classe rare compte autant qu'une fréquente) ;
  - fausses alertes (un fond sonore pris pour un événement) ;
  - événements manqués ;
  - latence CPU pour 5 s de son ;
  - nombre de paramètres.
- **Contrôle de biais.** Dans chaque enregistrement de tir de test, on garde
  un morceau d'ambiance seule, loin de la détonation. Un modèle qui y entend
  un « coup de feu » reconnaît le lieu d'enregistrement, pas le tir.

## Candidats

| nom | principe |
|---|---|
| `soundcnn` | notre petit CNN (`train_audio.py`), entraîné de zéro sur log-mel 8 kHz |
| `mobilenet_mel` | MobileNetV3-small pré-entraîné sur images (ImageNet), ré-entraîné sur les spectrogrammes |
| `ast_probe` | Audio Spectrogram Transformer (MIT, pré-entraîné sur AudioSet) figé + régression logistique |
| `clap_probe` | encodeur audio CLAP (LAION) figé + régression logistique |
| `clap_zeroshot` | CLAP sans aucun entraînement : on compare le son à des phrases (« a gunshot »…) |
| `panns_probe` | PANNs CNN14 (Kong et al., AudioSet) figé + régression logistique |

Non testés, faute de chargement sûr :
- **BEATs** (98,1 % sur ESC-50, le meilleur publié) : il faut le code du dépôt
  Microsoft et un checkpoint pickle hébergé par des tiers, l'URL officielle
  étant cassée ;
- **CED** et **EfficientAT** : il faut exécuter le code de leur dépôt.

On pourra les ajouter plus tard en vérifiant leurs sources.

## Résultats du 20/12/2026 (610 extraits)

| modèle | F1 macro | fausses alertes | biais (ambiance prise pour un tir) | latence 5 s | paramètres |
|---|---|---|---|---|---|
| clap_probe | 0,997 | 0,3 % | **95,9 %** | 257 ms | 28 M |
| ast_probe | 0,983 | 0,3 % | **98,2 %** | 1 928 ms | 86 M |
| panns_probe | 0,959 | 1,9 % | **57,1 %** | 172 ms | 82 M |
| mobilenet_mel | 0,792 | 23,3 % | 32,9 % | 33 ms | 1,5 M |
| soundcnn | 0,715 | 11,4 % | 1,2 % | 11 ms | 0,6 M |
| clap_zeroshot | 0,559 | 70,6 % | 78,2 % | 268 ms | 28 M |

## Ce qu'on en conclut

1. **Les scores de `coup_de_feu` ne sont pas fiables pour l'instant.** Les
   trois meilleurs modèles classent plus de la moitié des morceaux
   d'ambiance seule (sans aucun tir) comme « coup de feu », et jusqu'à 98 %
   pour AST. Ils ont appris le lieu d'enregistrement, car tous nos tirs
   viennent de la même forêt du Belize et aucun fond sonore n'en vient. Leur
   F1 proche de 1 est donc trompeur. La correction se fait côté données :
   importer les fonds sonores Katsis (même forêt, sans tir), puis relancer le
   banc. Avec les mêmes micros des deux côtés, le modèle sera obligé
   d'apprendre la détonation.

2. **Les modèles pré-entraînés sont nettement meilleurs avec si peu de
   données.** On le voit sur `moteur` et `tronconneuse`, qui ne sont pas
   touchés par ce biais (toutes les classes y viennent d'ESC-50) :

   | F1 | clap_probe | ast_probe | panns_probe | mobilenet_mel | soundcnn |
   |---|---|---|---|---|---|
   | moteur | 1,000 | 0,962 | 0,925 | 0,488 | 0,430 |
   | tronconneuse | 0,988 | 0,976 | 0,950 | 0,850 | 0,690 |

   Avec 40 exemples par classe, un réseau entraîné de zéro ne peut pas
   rivaliser avec un modèle qui a déjà entendu deux millions de sons
   (AudioSet).

3. **Le zéro-shot CLAP n'est pas utilisable tel quel** : 70 % de fausses
   alertes, car « forêt calme » se décrit mal par une phrase. On peut
   l'oublier pour la décision.

4. **Coût sur CPU** : CLAP prend environ 0,26 s pour 5 s de son, ce qui est
   acceptable pour un serveur. AST prend près de 2 s, c'est trop lent pour
   un gain nul. PANNs est rapide mais moins précis et plus biaisé.

## Recommandation

**Retenir l'encodeur audio CLAP figé, avec une régression logistique par-dessus.**

Avant de le valider :
1. Importer les fonds sonores Katsis
   (`import_sound_datasets.py --only katsis --katsis <zip>`) et ajouter des
   ambiances de forêt locale.
2. Relancer `bench_sound.py`. Le critère est que la colonne biais descende
   près de 0 % tout en gardant un rappel des tirs élevé. Si ce n'est pas le
   cas, rien n'est réglé.

Pour la production, il faudra encore :
- exporter l'encodeur CLAP en ONNX ;
- reproduire son prétraitement (mel 48 kHz) dans `mediaserver/preprocess.py` ;
- adapter `train_audio.py` pour qu'il apprenne la tête au-dessus des
  embeddings.

`soundcnn` reste une solution de secours très légère (11 ms). C'est aussi le
seul modèle peu biaisé aujourd'hui (1,2 %), probablement grâce à la
normalisation de chaque extrait. Mais il est trop imprécis sur moteur et
tronçonneuse.

Limites :
- 610 extraits, et seulement 21 rafales de tirs indépendantes : les écarts
  de quelques points ne sont pas significatifs.
- Les morceaux d'ambiance durent 1,6 à 3,5 s et sont complétés par du
  silence ou répétés selon le modèle. Cela peut légèrement avantager les
  modèles qui voient ce silence, comme soundcnn.

Sources des chiffres publiés : BEATs (arXiv 2212.09058), AST (95,6 % sur
ESC-50), CLAP (82,6 % en zéro-shot, ~96,7 % avec une tête), cartes Hugging
Face de CED-tiny et d'EfficientAT.
