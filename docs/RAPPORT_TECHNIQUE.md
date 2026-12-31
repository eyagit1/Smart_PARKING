# Smart Parking Monitoring : rapport technique

> Les passages « À compléter » attendent les mesures sur vidéos réelles. Aucun chiffre ne doit y être ajouté sans provenir des scripts d'évaluation.

## 1. Problématique

Un gestionnaire de parking a besoin de savoir combien de véhicules entrent et sortent, quelles places sont libres et combien de temps elles sont occupées. Les capteurs installés sur chaque place sont coûteux. Une caméra fixe peut couvrir plusieurs places, à condition de transformer ses images en informations fiables.

**Objectif :** concevoir une application qui, à partir d'une vidéo ordinaire, suit les véhicules et produit des indicateurs d'exploitation. Une nouvelle vidéo ne doit demander ni modification du code ni réentraînement.

## 2. Architecture

1. **Détection :** YOLO11n localise les véhicules sur chaque image.
2. **Suivi :** ByteTrack attribue un identifiant stable à chaque véhicule.
3. **Comptage :** une ligne virtuelle orientée produit les entrées et les sorties.
4. **Occupation :** les véhicules sont associés aux places dessinées.
5. **Exploitation :** statistiques, base SQLite et interface Streamlit.

La vision et la logique de parking ne partagent que des structures de données documentées. Chaque partie peut donc être testée et modifiée séparément.

## 3. Choix méthodologiques

**Détection.** YOLO11n est préentraîné sur COCO, qui contient les classes voiture, moto, bus et camion. Selon Ultralytics, il atteint 39,5 de mAP@50:95 sur COCO avec 2,6 M de paramètres, contre 37,3 et 3,2 M pour YOLOv8n. Sa petite taille convient à un ordinateur portable.

**Suivi.** La détection traite chaque image séparément ; le suivi relie les images entre elles. ByteTrack prédit la position de chaque véhicule avec un filtre de Kalman, associe d'abord les détections sûres, puis les détections faibles. Cette seconde étape aide à conserver un véhicule partiellement caché. BoT-SORT est intégré pour comparaison.

**Comptage.** Le point suivi est le milieu du bas de la boîte, proche du contact avec le sol. Un passage est compté si la trajectoire coupe réellement le segment et si le véhicule reste ensuite nettement de l'autre côté pendant plusieurs images. Un véhicule qui hésite sur la ligne n'est donc compté qu'une fois, tandis qu'une vraie nouvelle entrée est comptée après une sortie.

**Occupation.** La partie basse de la boîte est comparée au polygone de chaque place, et un véhicule occupe une seule place. L'état change après 2 s (occupée) ou 3 s (libre), ce qui ignore les véhicules de passage. La différence « entrées moins sorties » n'est pas utilisée comme occupation : elle supposerait de connaître l'état initial et tous les accès.

**Fine-tuning.** Non réalisé. Il ne serait justifié que si les mesures montraient une insuffisance des poids préentraînés.

## 4. Données

Vidéos filmées par le binôme, séparées par enregistrement complet en développement, validation, test et vidéo inédite pour la soutenance. Séparer les images d'une même vidéo créerait une fuite de données, car des images voisines sont presque identiques.

PKLot et CNRPark+EXT contiennent des images fixes : ils peuvent servir à étudier l'occupation, mais pas à évaluer un suivi temporel.

*À compléter : nombre et durée des vidéos, lieux, conditions, nombre d'images annotées.*

## 5. Expérimentations et résultats

Les métriques sont la précision, le rappel, le F1 et la mAP pour la détection ; HOTA, MOTA, IDF1 et les changements d'identité pour le suivi ; l'erreur absolue moyenne et la précision/rappel des événements pour le comptage ; l'exactitude et le F1 pour l'occupation.

Le fonctionnement du logiciel a été vérifié par des tests automatisés et par une vidéo synthétique aux réponses connues. Cette vidéo ne mesure pas la performance réelle.

*À compléter : tableaux de `docs/EXPERIMENTS.md`, comparaison ByteTrack / BoT-SORT, analyse des erreurs.*

## 6. Limites

- Un changement d'identifiant exactement sur la ligne peut faire manquer un passage.
- Un véhicule garé sur deux places n'en occupe qu'une dans l'application.
- Les véhicules petits, éloignés ou très cachés peuvent être manqués.
- La caméra doit rester fixe après la configuration.
- Le jeu de test est petit : les résultats décrivent nos vidéos, pas tous les parkings.

*À compléter : limites observées sur les vidéos réelles.*

## 7. Répartition du travail

- **Étudiante / étudiant 1 :** vision, suivi, comptage et leur évaluation.
- **Étudiante / étudiant 2 :** occupation, statistiques, base de données, interface et évaluation de l'occupation.

*À compléter par le binôme : contributions réelles de chacun, et usage d'un assistant de programmation (Claude Code) selon les règles de l'établissement.*

## Références

- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, arXiv:2110.06864.
- Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, arXiv:2206.14651.
- Ultralytics, documentation de [YOLO11](https://docs.ultralytics.com/models/yolo11/) et [YOLOv8](https://docs.ultralytics.com/models/yolov8/).
- Almeida et al., *PKLot - A robust dataset for parking lot classification*, 2015.
