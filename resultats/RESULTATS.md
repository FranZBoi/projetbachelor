# Synthèse des mesures - Travail de bachelor
**Système de suivi autonome pour robot mobile**
Francesco Corvaglia - HEPIA - août 2026

Document de référence pour la rédaction. Chaque résultat est accompagné de
son protocole et de ses réserves d'interprétation.

---

## 1. Plateforme et architecture

### 1.1 Configuration matérielle et logicielle retenue

| Élément | Valeur |
|---|---|
| Robot | Husarion ROSbot 2 Pro, ROS 2 Humble, Docker |
| Caméra | Orbbec Astra, **320×240** couleur, profondeur désactivée en exploitation |
| LiDAR | Slamtec RPLIDAR A3, 12,9 Hz |
| Poste de traitement | Lenovo IdeaPad Flex 5, i5-1135G7 (4c/8t), 16 Go, Ubuntu 24.04 |
| Détecteur retenu | YOLOv8n, `imgsz=320`, CPU, tracker ByteTrack |
| Réseau | Wi-Fi via partage de connexion mobile |

ROS 2 Humble sur le PC est déployé en conteneur : Ubuntu 24.04 ne fournit
que Jazzy, et la communication inter-distributions n'est pas supportée.

### 1.2 Architecture logicielle

Séparation perception / commande via un message `suivi_msgs/Cible`
(azimut, distance, confiance, source). Le contrôleur ignore quel détecteur
l'alimente : changer d'approche ne demande aucune modification de la
commande, et deux approches sont comparables à conditions strictement
égales.

Module `fusion.py` partagé par tous les détecteurs - géométrie URDF,
estimation LiDAR, filtre temporel. **Nécessité méthodologique** : sans cette
factorisation, comparer MediaPipe à YOLO reviendrait à comparer deux
implémentations de fusion en même temps que deux détecteurs, et aucune
conclusion ne serait attribuable.

Deux images Docker distinctes (`bachelor-mediapipe`, `bachelor-yolo`)
montant le même workspace et les mêmes bags. Elles n'isolent que les
dépendances Python, jamais le code ni les données.

---

## 2. Architecture déportée : mesures réseau

Le traitement est déporté sur le PC, l'ordinateur embarqué (Intel Atom
x5-Z8350, 4 Go) ne pouvant faire tourner ni MediaPipe ni YOLO à une cadence
utilisable.

| Flux | Local robot | Sur Wi-Fi | Débit |
|---|---|---|---|
| Couleur compressée 320×240 | 30 Hz | **30,2 Hz** | 750 Ko/s |
| `/scan` (RPLIDAR A3) | ~13 Hz | **12,9 Hz** | 186 Ko/s |
| Profondeur brute 640×480 | 26–27 Hz | **4,4 Hz** | 2,6 Mo/s |

**Conclusion.** Couleur et LiDAR conservent leur cadence nominale sur le
réseau ; la profondeur s'effondre d'un facteur 6, avec une gigue atteignant
958 ms. Le producteur n'est pas en cause (26–27 Hz mesurés localement) :
la cause est la fragmentation UDP - un message de 0,61 Mo se découpe en
plus de 400 paquets, et un seul fragment perdu invalide le message entier.

-> **La carte de profondeur est exclue de la boucle de commande temps réel.**
Premier des trois arguments convergents en faveur du LiDAR comme source de
distance.

### Note de méthode
La découverte DDS échouait initialement malgré un ping fonctionnel : le
pare-feu du PC bloquait les réponses UDP sur les ports 7400+. L'ICMP passant
par défaut, le ping donnait une fausse impression de connectivité complète.
Diagnostic par élimination : `network_mode: host` -> ping retour ->
`ros2 multicast send/receive` -> `ufw status`.

---

## 3. Calibration caméra <-> LiDAR

Trois étapes successives, chacune corrigeant la précédente.

**1. Balayage empirique.** En prenant la profondeur comme référence, on
balaie les 360 décalages angulaires possibles et on retient celui qui
minimise l'écart médian. Minimum net à −175°, écart médian 0,300 m contre
2,027 m au pire décalage.

**2. Lecture de `/tf_static`.** La transformation
`slamtec_rplidar_a2_link -> laser` déclare un lacet de **exactement 180°**.
Valeur retenue : la géométrie déclarée prime sur l'estimation, que le
secteur d'échantillonnage ne pouvait de toute façon pas résoudre plus
finement que sa propre largeur.

**3. Composition des chaînes URDF dans `base_link`.** Laser à x = +0,020 m,
centre optique couleur à x = −0,016 m : le LiDAR est 3,6 cm en avant.
Correction invisible pour un balayage purement angulaire.

### Correction majeure : secteur angulaire adaptatif

Un secteur fixe de ±5° couvre 0,17 m de largeur réelle à 1 m mais 0,61 m à
3,5 m, et finit par englober l'arrière-plan. Comme l'estimateur retient le
groupe de faisceaux le plus proche, le biais grandissait avec la distance.

Solution : déduire le secteur de l'empreinte de la cible dans l'image
(écartement des hanches pour MediaPipe, bords de la boîte pour YOLO), ce qui
le met à l'échelle automatiquement.

| Métrique (plage 0,5–3 m) | Avant | Après |
|---|---|---|
| Biais signé médian | −0,475 m | **−0,013 m** |
| LiDAR plus court que profondeur | 92,0 % | **51,2 %** |
| Écart médian | - | 0,369 m |

Le biais systématique disparaît complètement - 51,2 % équivaut à un tirage
à pile ou face.

---

## 4. Vérité terrain : exactitude des estimateurs de distance

**Protocole.** Robot immobile, personne debout **face au robot**, tibias au
niveau de marques au mètre déroulé à 1, 2 et 3 m. Trois paliers de ~90
images chacun, détection à 100 %. Bag `02_verite_terrain`.
**Condition : intérieur, à contre-jour.**

### LiDAR

| Référence | n | Médiane | Biais | Écart-type |
|---|---|---|---|---|
| 1,00 m | 89 | 1,096 m | **+0,096 m** | 0,002 m |
| 2,00 m | 90 | 2,142 m | **+0,142 m** | 0,004 m |
| 3,00 m | 88 | 3,142 m | **+0,142 m** | 0,255 m |

Erreur absolue moyenne : **0,127 m**. Biais constant, donc corrigeable.
Répétabilité remarquable - 2 à 4 mm d'écart-type sur les deux premiers
paliers.

### Caméra de profondeur

| Référence | n | Médiane | Biais |
|---|---|---|---|
| 1,00 m | 89 | 1,171 m | +0,171 m |
| 2,00 m | 90 | 4,553 m | **+2,553 m** |
| 3,00 m | 90 | 4,437 m | **+1,437 m** |

Erreur absolue moyenne : **1,387 m**.

**Interprétation.** Le palier à 1 m est correct ; au-delà, les valeurs sont
aberrantes. L'écart-type de 8 mm au palier 3 indique que l'estimateur mesure
quelque chose de **fixe** - mur ou plafond derrière la personne - et non la
cible. L'Astra fonctionne par lumière structurée infrarouge : à contre-jour,
le motif projeté est noyé et aucune mesure valide ne revient sur le torse
au-delà d'environ 1,5 m.

### Réserves à mentionner
- Le verdict porte sur **la carte de profondeur telle qu'exploitée ici**
  (médiane sur fenêtre 11×11 px), pas sur le capteur dans l'absolu. Un
  extracteur plus robuste - masque sur la silhouette, rejet des valeurs
  incompatibles avec la taille apparente - donnerait probablement mieux.
- Le bag a été tourné à contre-jour, condition défavorable à la lumière
  structurée. Le résultat documente cette condition, pas toutes.
- Le biais LiDAR de +0,13 m inclut la constante `LIDAR_AVANCE_M = +0,036 m`
  appliquée dans le code ; sans elle, le biais serait de +0,09 m. Le signe
  de cette correction est probablement à revoir.

**Conclusion.** Troisième argument convergent : le LiDAR est le seul
estimateur de distance exploitable au-delà d'un mètre dans ces conditions.
Erreur de 0,13 m contre plus d'un mètre.

---

## 5. Comparaison des détecteurs de personne

Bag `01_deplacement_test`, 1315 images, conditions et code de fusion
identiques.

| Approche | Inférence | FPS | Détection |
|---|---|---|---|
| MediaPipe heavy (`complexity=2`) | 55,0 ms | 18,2 | 46,9 % |
| MediaPipe full (`complexity=1`) | 33,6 ms | 29,7 | 49,3 % |
| MediaPipe lite (`complexity=0`) | 29,2 ms | 34,2 | 50,1 % |
| YOLOv8n `imgsz=640` | 72,3 ms | 13,8 | 48,2 % |
| **YOLOv8n `imgsz=320`** | **19,0 ms** | **52,6** | **48,1 %** |

**Résultat principal.** Le même schéma se répète deux fois : *augmenter la
capacité du modèle ou la résolution d'entrée dégrade la vitesse sans
améliorer la détection.* MediaPipe heavy est plus lent **et** moins bon que
lite ; YOLO 640 est 3,8× plus coûteux pour 0,1 point de différence.

Cause commune : la résolution du capteur (320×240) est le facteur limitant,
pas le modèle. L'information n'est pas dans l'image.

**YOLO est ~1,5× plus rapide que MediaPipe pour un taux équivalent**, ce qui
est contre-intuitif au regard de la littérature. Explication : YOLOv8n à
320 px est un très petit réseau, tandis que MediaPipe enchaîne deux modèles
(détecteur puis landmarks) et calcule 33 points dont seuls 4 sont utilisés.

### Réserves
- Les deux taux ne mesurent pas exactement la même chose : MediaPipe exige
  des hanches visibles, YOLO une boîte de confiance ≥ 0,5.
- Le taux ~48–50 % reflète le bag (sorties de champ volontaires), pas une
  limite des algorithmes. Deux détecteurs radicalement différents y
  convergent, ce qui le confirme.
- Un essai en 640×480 source a été conduit : `/cible` chute et la latence de
  commande devient inacceptable avec deux nœuds d'inférence simultanés.
  Configuration finale : **320×240**.

---

## 6. Suivi d'identité et robustesse multi-personnes

Bag `04_deux_personnes`, 1812 images, jusqu'à 3 personnes simultanées.
YOLOv8n + ByteTrack, verrouillage sur identifiant de piste.

| Métrique | Valeur |
|---|---|
| Au moins une personne détectée | 1699 (93,8 %) |
| Cible verrouillée | 1559 (86,0 %) |
| Pistes distinctes créées | 7 |
| **Changements d'identité pendant verrouillage** | **0** |
| Abandons de piste (sorties de champ) | 4 |

### Chronologie détaillée

| t (s) | Événement | Identifiant | Comportement |
|---|---|---|---|
| 28 | Un tiers passe **devant** la cible, occultation | #1 -> #1 | **identité maintenue** |
| 40 | La cible sort du champ | #1 abandonné | ré-acquisition sur #5 |
| 47 | Retour dans le champ | #6 | nouvelle identité, redevient cible |
| 52 | Retour final | #8 | nouvelle identité, redevient cible |

**Résultat central.** ByteTrack maintient l'identité à travers une
occultation par un tiers, sans modèle d'apparence, par la seule continuité
de position. À comparer au suivi par couleur du projet de semestre, qui
perdait la cible dès qu'une surface de teinte similaire apparaissait.

**Comportement de MediaPipe sur le même bag** : la cible est totalement
perdue lorsqu'une personne passe devant - MediaPipe Pose ne produit qu'un
seul squelette et n'a aucune notion d'identité. Deux captures au même
instant (t = 28 s) constituent la figure la plus démonstrative du chapitre.

### Limite à énoncer honnêtement
Le système **maintient** l'identité à travers les occultations partielles,
mais ne la **ré-identifie pas** après une sortie de champ prolongée. Toute
reprise passe par la politique d'acquisition - « la personne la plus proche
au centre » - qui peut désigner quelqu'un d'autre.

En usage réel : un robot qui perd son utilisateur plus d'une demi-seconde
peut se verrouiller sur un tiers. C'est le problème de la ré-identification
de personne, que DeepSORT aborde par un descripteur d'apparence appris
(Wojke et al., 2017).

### Coût du verrouillage
48,1 % de détection -> 41,5 % de cible verrouillée (bag 01), soit 6,6 points.
Compromis explicite entre réactivité et stabilité d'identité, imposé par
`n_confirmation = 5` et `n_abandon = 15`.

---

## 7. Commande gestuelle

### 7.1 Vocabulaire déterminé par la mesure

MediaPipe Hands détecte de façon fiable une **main ouverte**, mais peine sur
un poing avec index tendu : son détecteur cherche la région de la paume et
de ses articulations, et une main fermée offre une surface plus compacte,
moins de structure interne, donc un signal plus faible.

Le vocabulaire a donc été bâti sur le geste que le détecteur voit bien, la
discrimination portant sur l'orientation de l'axe de la paume (poignet ->
base du majeur), grandeur stable dès lors que la main est détectée :

- main ouverte, **doigts vers le haut** -> STOP (suspend le suivi)
- main ouverte, **doigts vers le bas** -> SUIVRE (reprend le suivi)

Un retour au neutre est exigé entre deux commandes : en baissant le bras
après un STOP, la main traverse l'orientation basse et déclencherait un
SUIVRE involontaire.

### 7.2 Recadrage adaptatif

À 2 m sur une image 320×240, une main occupe une trentaine de pixels.
Le nœud recadre une vignette autour de la cible - dimensionnée d'après la
distance publiée dans `Cible` - puis l'agrandit à 384 px avant inférence.

### 7.3 Portée mesurée

Bags `05_gestes` (contre-jour) et `06_gestes_bon_eclairage`.

| Distance | Bon éclairage | Contre-jour |
|---|---|---|
| ~1 m | **92 %** | 59 % |
| ~2 m | **92 %** | 13 % |
| ~3 m | **54 %** | 3 % |
| ~4 m | 0 % | - |
| **Global** | **77,7 %** | **22,1 %** |

Détection de personne : 100 % en bon éclairage, 81,9 % à contre-jour.
Inférence MediaPipe Hands : 11–12 ms.

**L'éclairage est le facteur dominant** - un rapport de 3,5 sur le taux
global, bien devant la distance, la résolution ou le prétraitement.

### 7.4 Apport du recadrage

| Condition | Global | à ~3 m |
|---|---|---|
| Avec recadrage | **77,7 %** | **54 %** |
| Sans recadrage | 65,3 % | 26 % |

Gain de 12 points au global, et un doublement à 3 m - exactement là où il
doit compter.

### 7.5 Apport de CLAHE : résultat négatif

| Condition (bag contre-jour) | Main détectée |
|---|---|
| Avec CLAHE (clip 2,5) | 22,1 % |
| Sans CLAHE | 22,3 % |

**CLAHE n'améliore pas la détection.** Le problème n'est pas le contraste
local mais l'exposition de la caméra elle-même, qui rend la personne en
silhouette : aucune égalisation ne peut récupérer de l'information dans des
pixels saturés vers le noir.

Nuance intéressante : CLAHE modifie en revanche la **répartition des
classes** (74 STOP à 1 m contre 22 sans). Il aide donc la classification une
fois la main détectée, sans aider la détection. Deux effets distincts, à
présenter comme tels.

---

## 8. Validation des détections MediaPipe

Bag `03_scene_vide` - 543 images d'une pièce encombrée, sans personne.

**Résultat : 0,0 % de détection.** MediaPipe n'hallucine pas sur cette
scène.

**Réserve importante** : ceci ne mesure pas le gain du module de validation,
mais montre qu'il n'y avait rien à filtrer dans ces conditions. La
justification théorique du module reste valable - BlazePose emploie un
détecteur de visage comme substitut à un détecteur de personne, et le modèle
de landmarks est ensuite contraint de produire 33 points dans la région
proposée, sans pouvoir répondre « il n'y a personne ici » (Bazarevsky et
al., 2020).

---

## 9. Session de démonstration

Bag `07_demo_suivi`, 67 s, chaîne complète en fonctionnement.

| Métrique | Valeur |
|---|---|
| Gestes reconnus | **18** en 67 s |
| Transitions d'état | 16 |
| Temps en PAUSE | 35,9 s (53,2 %) |
| Temps en SUIVI | 25,5 s (37,8 %) |
| v max commandée | 0,350 m/s |
| v max mesurée (odométrie) | 0,382 m/s |

**Ce que ce bag démontre** : la fiabilité de l'interaction gestuelle - 18
commandes reconnues, aucune fausse détection apparente, transitions d'état
cohérentes.

**Ce qu'il ne démontre pas** : la régulation de distance. Le robot étant en
PAUSE plus de la moitié du temps, il n'a jamais convergé durablement vers sa
consigne (médiane 1,59 m pour une consigne de 0,70 m). Le minimum atteint,
0,67 m, montre néanmoins qu'il converge quand on l'y laisse.

**Anomalie à signaler** : l'odométrie dépasse la commande de 9 %. Ne peut
venir de la rampe d'accélération, qui ne fait que limiter la montée.
Probable facteur d'échelle d'odométrie (diamètre de roue, glissement des
pneus tout-terrain) - à présenter comme incertitude de mesure.

---

## 10. Validation en extérieur

Suivi fonctionnel en extérieur, à l'ombre comme à contre-jour, avec la
caméra RGB et le LiDAR seuls.

Confirme par l'expérience ce que la théorie annonçait : la caméra de
profondeur, fonctionnant par lumière structurée infrarouge, y aurait été
inutilisable. Répond à l'objectif d'expérimentation extérieure de l'énoncé.

---

## 11. Configuration finale retenue

### Perception
```
Caméra        : 320×240, profondeur désactivée
Détecteur     : YOLOv8n, imgsz=320, conf=0.5, CPU
Tracker       : ByteTrack, n_confirmation=5, n_abandon=15
LiDAR         : décalage 180° (URDF), secteur adaptatif + 2° de marge,
                groupe le plus proche, médiane glissante 15 images,
                rejet des sauts > 0,8 m
```

### Commande
```
Consigne          : 0,70 m       Zone morte    : ±0,25 m
Distance sécurité : 0,40 m       v_max         : 0,60 m/s
kp linéaire       : 0,50         kp angulaire  : 1,20
Accél. linéaire   : 1,00 m/s²    Freinage      : 70°
Délai recherche   : 0,70 s       Chien de garde: 0,40 s
Fréquence         : 20 Hz
```

### Gestes
```
Recadrage    : facteur 3,0, décalage haut 0,5, traitement 384 px
Classification: seuil d'orientation 0,7, minimum 3 doigts tendus
Confirmation : 10 images traitées, retour au neutre obligatoire
```

---

## 12. Apports par rapport au projet de semestre

| Limite du prototype ArUco | Traitement |
|---|---|
| Marqueur physique porté par la cible | Détection directe de personne (YOLO / MediaPipe) |
| Avance à vitesse constante | Régulation proportionnelle avec zone morte |
| Oscillations à vitesse élevée | Rampe d'accélération + freinage en virage |
| Recherche déclenchée trop vite | État ATTENTE avant RECHERCHE |
| Pas de distinction cible / obstacle | Identité de piste ByteTrack |
| Aucune modalité de commande | Commande gestuelle |
| - | Chien de garde (spécifique à l'architecture déportée) |

---

## 13. Limites et perspectives

**Ré-identification.** Le système ne retrouve pas sa cible après une sortie
de champ prolongée. Piste : descripteur d'apparence (DeepSORT).

**Portée gestuelle conditionnée par l'éclairage.** 92 % en bonne lumière
contre 13 % à contre-jour à 2 m. Piste : contrôle de l'exposition caméra,
non exposé par le driver Husarion.

**Estimateur de profondeur perfectible.** Le verdict de la section 4 porte
sur la méthode d'extraction autant que sur le capteur.

**Champ de vision restreint.** ~60°, hérité du projet de semestre et non
traité ici.

**Ressources de calcul.** Deux nœuds d'inférence simultanés saturent le PC
en 640×480, ce qui a imposé le 320×240. Piste : export OpenVINO sur iGPU
Intel (non abouti - la syntaxe `device=intel:gpu` n'existe pas dans
Ultralytics 8.2).

---

## Annexe - Incidents techniques notables

**Pare-feu et découverte DDS.** Ping fonctionnel mais `ros2 topic list` vide :
ufw bloquait les ports UDP 7400+. Symptôme trompeur, à revérifier à chaque
changement de sous-réseau.

**Désynchronisation micro-ROS.** Moteurs muets alors que `/cmd_vel` arrivait
à 20 Hz, après plusieurs redémarrages de la pile Docker. Un `compose up` ne
suffit pas : cycle d'alimentation complet du robot nécessaire.

**Permissions Docker.** Fichiers créés par les conteneurs appartenant à root
-> `--user $(id -u):$(id -g)` dans les scripts de lancement.

**Types de messages personnalisés et rosbag2.** `/cible` n'a pas été
enregistré par le conteneur générique, qui ne connaît pas
`suivi_msgs/Cible`. Contournement : rejeu hors ligne de la perception pour
reconstituer la donnée.