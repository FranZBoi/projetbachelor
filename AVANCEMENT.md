# Session 1 — Architecture déportée PC ↔ ROSbot 2 Pro
Date : 3 août 2026

## Objectif
Valider et mesurer le lien PC ↔ robot prévu par le schéma d'architecture
globale (Figure 1, rapport préliminaire).

## Configuration
- **PC** : IdeaPad Flex 5, i5-1135G7 (4c/8t), 16 Go, iGPU Iris Xe, Ubuntu 24.04.
  ROS 2 Humble en conteneur (24.04 ne fournit que Jazzy → Docker pour homogénéité).
- **Robot** : pile `~/rosbot-telepresence/` — services rosbot + astra + rplidar.
- **Réseau** : partage de connexion 4G, 10.168.196.0/24 (robot .60, PC .87).

## Modifications
**compose.yaml (robot)**
- `network_mode: host` + `ipc: host` + `ROS_DOMAIN_ID=0` sur les 3 services
  (sans cela le DDS reste confiné au réseau bridge de Compose)
- service `rplidar` réactivé ; mapping port 5000 retiré ; variables LiDAR
  alignées sur les noms réels du `.env`

**params/astra.yaml (robot)**
- `enable_depth`, `depth_registration`, `color_depth_synchronization` → true

**PC**
- ufw : `allow proto udp from 10.168.196.0/24 port 7400:7600`

## Problème résolu
`ros2 topic list` vide côté PC malgré SSH et ping fonctionnels.
Diagnostic par élimination : network_mode host OK → ping retour OK →
multicast OK (`ros2 multicast send/receive`) → **ufw actif sans port DDS
autorisé**. L'ICMP passant par défaut donnait une fausse impression de
connectivité. Une config Fast DDS en peers unicast (`fastdds_peers.xml`)
s'est révélée inutile ; conservée pour un réseau sans multicast.

## Mesures
| Flux | Local robot | Sur Wi-Fi | Débit Wi-Fi |
|---|---|---|---|
| `/camera/color/image_raw/compressed` (320×240) | 30 Hz | **30,2 Hz** | 750 Ko/s |
| `/scan` (RPLIDAR A3) | ~13 Hz | **12,9 Hz** | 186 Ko/s |
| `/camera/depth/image_raw` (640×480, 16 bits) | 26-27 Hz | **4,4 Hz** | 2,6 Mo/s |

Couleur et LiDAR : cadence nominale conservée, écart-type < 10 ms.
Profondeur : effondrement d'un facteur 6, gigue jusqu'à 958 ms. Producteur
non responsable (26-27 Hz en local) → cause = fragmentation UDP
(0,61 Mo ≈ 440 paquets, un fragment perdu invalide le message entier).

## Conclusions pour l'architecture
- Architecture déportée **validée** pour la vision couleur et le LiDAR.
- Profondeur **exclue de la boucle de commande temps réel** → étude hors ligne
  sur rosbags enregistrés localement.
- Le LiDAR devient la source de distance principale. Justification double :
  contrainte de transport mesurée + Astra à lumière structurée inutilisable
  en extérieur.
- Limite à quantifier : le LiDAR balaie à ~10 cm du sol (chevilles), la vision
  vise le torse. Hypothèse d'alignement vertical à vérifier, surtout en virage.

## Découvertes annexes
- Topics non documentés : `/range/{fl,fr,rl,rr}` (4 ToF → anti-collision
  indépendante de la vision) et `/led/{left,right}` (affichage d'état en démo).
- Couleur réellement en 320×240, pas 640×480 comme écrit dans le rapport de
  semestre → à corriger.
- Astra ne tient pas 30 Hz avec couleur + profondeur simultanées (USB 2.0).

## Vigilance
Règle ufw liée au sous-réseau du hotspot. Si le plan d'adressage change →
même symptôme trompeur (ping OK, topics vides). IP robot non fixe :
envisager réservation DHCP ou routeur dédié.

## Prochaines étapes
1. `depth_width/height: 320/240` (allège l'USB + aligne sur la couleur)
2. Rosbags de référence enregistrés **sur le robot** (profondeur pleine
   cadence), rapatriés par scp — surveiller les 32 Go d'eMMC
3. Refactoring : séparer perception et commande via un message de cible commun


# Session 2 — Perception MediaPipe et premier prototype fonctionnel
Date : 5 août 2026

## Objectif
Développer et valider une chaîne de suivi de personne sans marqueur,
d'abord hors ligne sur rosbag, puis en boucle fermée sur le robot.

## Préparation
- Nettoyage Docker sur le robot : 19 → 4 images, disque 93 % → 45 %
  (15 Go libres). Quatre générations d'images Husarion accumulées.
- Profondeur ramenée en 320×240 : passe de 26-27 Hz à 30 Hz stables,
  et s'aligne enfin sur la résolution couleur.
- Environnement de dev PC : image `bachelor-dev` (ROS 2 Humble + MediaPipe
  0.10.14 + OpenCV 4.11 + NumPy 1.26.4, épinglé pour éviter les conflits
  d'ABI). Ubuntu 24.04 ne fournissant que Jazzy, tout passe par Docker.

## Jeu de données
- `01_deplacement_test` : 44 s, une personne se déplaçant librement
  (gauche/droite, proche/loin, sorties de champ), environnement encombré.
- Débit d'enregistrement mesuré : 5,3 Mo/s avec profondeur, soit ~45 min
  dans les 15 Go disponibles. Aucune perte à l'écriture (eMMC suffisante).

## Résultats de perception (1315 images)
| `model_complexity` | Inférence | FPS | Détection |
|---|---|---|---|
| 0 (lite) | 29,2 ms | 34,2 | 50,1 % |
| 1 (full) | 33,6 ms | 29,7 | 49,3 % |
| 2 (heavy) | 55,0 ms | 18,2 | 46,9 % |

Le modèle heavy est **à la fois plus lent et moins performant** : à 320×240
sa capacité supplémentaire ne trouve pas d'information à exploiter.
Argument mesuré pour retenir le modèle lite.

Le taux de détection ~50 % n'est pas une métrique : les sorties de champ
étaient volontaires. Il le deviendra avec des scénarios cadrés.

## Calibration caméra ↔ LiDAR
Trois étapes successives, chacune corrigeant la précédente :

1. **Balayage empirique** (profondeur comme référence) → minimum net à
   −175°, écart médian 0,300 m contre 2,027 m au pire décalage.
2. **Lecture de `/tf_static`** → `slamtec_rplidar_a2_link -> laser`,
   lacet exactement 180°. Valeur retenue : la géométrie déclarée prime
   sur l'estimation, que le secteur de ±5° ne pouvait pas résoudre
   plus finement que sa propre largeur.
3. **Composition des chaînes URDF dans `base_link`** → laser à x=+0,020 m,
   centre optique couleur à x=−0,016 m : le LiDAR est 3,6 cm en avant et
   lit d'autant moins. Correction absente du balayage angulaire.

## Correction majeure : secteur angulaire adaptatif
Un secteur fixe de ±5° couvre 0,17 m de largeur réelle à 1 m mais 0,61 m
à 3,5 m, et finit par englober l'arrière-plan. Comme l'estimateur retient
le groupe le plus proche, le biais grandissait avec la distance.

Solution : déduire le secteur de l'écartement des hanches dans l'image,
ce qui le met à l'échelle automatiquement.

| Métrique (plage 0,5-3 m) | Avant | Après |
|---|---|---|
| Biais signé médian | −0,475 m | **−0,013 m** |
| LiDAR plus court que profondeur | 92,0 % | **51,2 %** |
| Écart médian | — | 0,369 m |

Le biais systématique disparaît complètement (51,2 % ≈ pile ou face).

## Phénomènes identifiés
- **Oscillation de foulée** : le LiDAR balaie à hauteur de cheville, qui
  avance et recule autour du bassin à chaque pas. Sur un cycle complet
  l'effet s'annule → produit de la **dispersion, pas du biais**. Explique
  l'essentiel des 0,369 m résiduels. Traité par médiane glissante.
- **Occultation des jambes** : quand le bas du corps passe derrière un
  meuble, la vision détecte toujours le torse mais le LiDAR mesure
  l'obstacle ou le mur au-delà (0,80 m vs 4,15 m relevés). Mode de
  défaillance structurel de la fusion, pas un artefact du lieu de test.
  Traité par rejet des sauts > 0,8 m entre images consécutives.

## Architecture logicielle
Séparation perception / commande via un message `suivi_msgs/Cible`
(azimut, distance, confiance, source). Le contrôleur ignore quel
détecteur l'alimente → changement d'approche sans toucher à la commande,
et comparaison entre approches à conditions strictement égales.
Le nœud ArUco du semestre pourra être recyclé comme baseline.

Le message custom n'existe que sur le PC : le robot publie ses capteurs
et consomme `/cmd_vel`, sans rien connaître du reste.

Paquets : `suivi_msgs` (ament_cmake) et `suivi_personne` (ament_python,
nœuds `detecteur_mediapipe` et `controleur`, launch paramétrable).

## Apports par rapport au prototype ArUco du semestre
- Régulation de distance proportionnelle avec zone morte (±0,25 m,
  dimensionnée sur l'écart de fusion mesuré) — le prototype avançait à
  vitesse constante.
- Rampe d'accélération sur les deux commandes — traite les oscillations
  à vitesse élevée relevées en 3.4 du rapport de semestre.
- Chien de garde 400 ms : sans message `Cible`, commande nulle. Protection
  indispensable en commande déportée par Wi-Fi.
- Sans distance fiable, le robot s'oriente mais n'avance pas.
- État ATTENTE avant RECHERCHE : une image ratée sur trente n'est pas une
  disparition.

## Résultat
Suivi de personne fonctionnel en boucle fermée, sans équipement porté par
la cible. Approche du point d'arrêt sans oscillation, suivi en marche
stable. Objectif principal du travail de bachelor atteint sur le plan
technique.

## Vigilance
IP du robot changée en cours de session (10.168.196.60 → 10.13.230.60),
nécessitant une nouvelle règle ufw. Symptôme si oublié : ping OK,
topics vides.

## Prochaines étapes
1. Vidéo de démonstration (fait / à faire)
2. Scénarios de test cadrés pour obtenir des taux de détection comparables
3. Bag de vérité terrain (distances au mètre ruban) : sans référence
   extérieure, impossible de dire lequel du LiDAR ou de la profondeur
   est le plus juste
4. Détecteur ArUco recyclé sur l'interface `Cible` → baseline chiffrée
5. YOLO + ByteTrack : identité de cible quand plusieurs personnes
6. Tests en extérieur (l'Astra à lumière structurée y sera inutilisable,
   le LiDAR devient la seule source de distance)




# Session 3 — Détection YOLO, commande gestuelle, campagne de mesures
Dates : 6 et 17 août 2026

## Architecture retenue
Deux images Docker distinctes (`bachelor-mediapipe`, `bachelor-yolo`) montant
le **même** workspace et les **mêmes** bags. Ultralytics tire PyTorch et
OpenVINO dont MediaPipe n'a pas besoin ; le code et les données restent
uniques, seules les dépendances diffèrent. C'est ce qui garantit que la
comparaison entre approches porte sur les détecteurs et non sur deux
implémentations parallèles.

Module `fusion.py` factorisé : géométrie URDF, estimation LiDAR, filtre
temporel. Chaque détecteur ne fournit que deux choses — un point d'ancrage
et les bornes horizontales de la cible. Sans cette factorisation, comparer
MediaPipe à YOLO reviendrait à comparer deux fusions en même temps.

Nœuds : `detecteur_yolo`, `detecteur_mediapipe`, `detecteur_gestes`,
`controleur`. Les trois premiers publient ou consomment `suivi_msgs/Cible`.

## Résultat principal : comparaison des détecteurs
Bag `01_deplacement_test`, 1315 images, conditions identiques.

| Approche | Inférence | FPS | Détection |
|---|---|---|---|
| MediaPipe heavy | 55,0 ms | 18,2 | 46,9 % |
| MediaPipe full | 33,6 ms | 29,7 | 49,3 % |
| MediaPipe lite | 29,2 ms | 34,2 | 50,1 % |
| YOLOv8n 640 | 72,3 ms | 13,8 | 48,2 % |
| **YOLOv8n 320** | **19,0 ms** | **52,6** | **48,1 %** |

Deux fois le même schéma : **augmenter la capacité du modèle ou la résolution
d'entrée dégrade la vitesse sans améliorer la détection.** Cause commune —
la résolution du capteur (320×240) est le facteur limitant, pas le modèle.

YOLO est ~1,5× plus rapide que MediaPipe pour un taux équivalent, ce qui est
contre-intuitif : MediaPipe enchaîne deux modèles et calcule 33 points dont
seuls 4 sont utilisés.

Réserve : les deux taux ne mesurent pas exactement la même chose (MediaPipe
exige des hanches visibles, YOLO une boîte à conf ≥ 0,5). La convergence
vers ~48-50 % reflète surtout le bag : dans la moitié des images la cible
est réellement hors champ ou occultée.

## Suivi d'identité (ByteTrack)
`SelecteurCible` : acquisition sur la plus grande boîte dans la bande
centrale, confirmée sur 5 images ; puis verrouillage sur l'identifiant, qui
prime sur toute autre candidate. Abandon après 15 images d'absence.

Coût mesuré du verrouillage : 48,1 % de détection → 41,5 % de cible
verrouillée, soit 6,6 points. Compromis explicite entre réactivité et
stabilité d'identité.

Limite connue : ByteTrack associe sur position et recouvrement, sans modèle
d'apparence. Une occultation par un tiers peut donc produire une
réattribution d'identifiant. C'est exactement ce que DeepSORT corrige.
Bag `04_deux_personnes` enregistré pour le quantifier.

## Commande gestuelle
Nœud séparé dans le conteneur MediaPipe, publiant sur `/geste`. Les deux
conteneurs partagent le bus DDS — usage direct de ce que ROS 2 permet.

**Recadrage adaptatif** : la vignette est dimensionnée d'après la distance
publiée dans `Cible`, puis agrandie à 384 px avant inférence. C'est ce qui
rend la détection possible à distance.

**Portée mesurée (320×240)** : ~4 m de face, ~3 m à contre-jour. Résultat
contre-intuitif — la résolution du capteur n'est pas le facteur limitant,
puisque la vignette couvre la même zone physique et est agrandie dans les
deux cas. Ce que j'avais pris pour un problème de résolution était un
problème de charge CPU.

**Vocabulaire déterminé par la mesure**, non choisi a priori : MediaPipe
Hands détecte bien une main ouverte, mal un poing avec index tendu (le
détecteur de paume cherche la région de la paume et de ses articulations ;
une main fermée offre moins de structure). Les deux commandes sont donc
bâties sur la main ouverte, discriminées par l'orientation de l'axe de la
paume :
- doigts vers le haut → STOP
- doigts vers le bas → SUIVRE

Retour au neutre obligatoire entre deux commandes : en baissant le bras
après un STOP, la main traverse l'orientation basse et déclencherait un
SUIVRE involontaire.

**Contre-jour** traité par CLAHE sur le canal L de l'espace LAB (et non sur
BGR, qui déformerait les teintes dont MediaPipe se sert). Le problème est
local — main sombre devant un fond clair — donc une égalisation globale,
comme celle du nœud ArUco du semestre, ne suffisait pas.

## Charge de calcul
Deux nœuds d'inférence simultanés provoquaient une latence de commande
sensible. Trois correctifs :
- bornage explicite des threads (`torch.set_num_threads(4)`,
  `cv2.setNumThreads(2)` / `(1)`) — PyTorch et OpenCV réclament chacun tous
  les cœurs, et la contention coûte plus qu'elle ne rapporte ;
- limitation de cadence du flux MJPEG **avant** encodage ;
- limitation de cadence du nœud gestes **avant** décodage JPEG.

Essai 640×480 pour tout : `/cible` chute, latence de commande inacceptable.
Configuration finale retenue : **320×240**, profondeur désactivée en live.

## Configuration finale
- Caméra : 320×240 couleur, `enable_depth: false` (live)
- YOLO : yolov8n, `imgsz=320`, CPU, tracker ByteTrack
- Contrôleur : consigne 0,70 m, zone morte ±0,25 m, sécurité 0,40 m,
  `v_max` 0,60 m/s, accélération 1,0 m/s², freinage à 70°,
  recherche après 0,7 s, chien de garde 0,40 s

## Bags enregistrés (17 août)
| Bag | Contenu | Usage |
|---|---|---|
| `02_verite_terrain` | 1/2/3 m au mètre ruban, avec profondeur | erreur LiDAR vs profondeur |
| `03_scene_vide` | 30 s sans personne | gain de la validation MediaPipe |
| `04_deux_personnes` | traversée + croisement | pertes d'identité YOLO vs MediaPipe |
| `05_gestes` | 3 distances, contre-jour | portée gestuelle |
| `06_gestes_bon_eclairage` | idem, lumière de face | effet de l'éclairage |
| `07_demo_suivi` | démo complète + `/cmd_vel`, `/cible`, `/geste`, `/suivi/etat` | figures de résultats |

Le bag 07 capture les **décisions** du robot, pas seulement sa perception :
vitesse commandée, distance estimée et changements d'état en fonction du
temps sont traçables.

## Validation extérieure
Suivi fonctionnel en extérieur, à l'ombre et à contre-jour. Confirme que la
caméra RGB seule suffit dehors — la profondeur Astra, à lumière structurée,
y aurait échoué. Répond à l'objectif d'essais extérieurs de l'énoncé.

## Incidents à retenir
- Fichiers créés par Docker appartenant à root → `--user $(id -u):$(id -g)`
  dans les scripts de lancement.
- `lapx` (algorithme hongrois de ByteTrack) absent de l'image, réinstallé à
  chaque conteneur éphémère → ajouté au Dockerfile.
- Moteurs muets alors que `/cmd_vel` arrivait à 20 Hz : désynchronisation
  micro-ROS après plusieurs redémarrages de la pile. Un `compose up` ne
  suffit pas, il faut un cycle d'alimentation complet du robot.

## Reste à faire (sur PC, sans robot)
1. Rejouer `04` avec les deux détecteurs → tableau des pertes d'identité
2. Exploiter `02` → erreur de distance contre référence mètre ruban
3. Rejouer `03` avec et sans validation → gain chiffré
4. Comparer `05` et `06` → portée gestuelle selon l'éclairage
5. Tracer les courbes du bag `07`
6. Montage vidéo (flux MJPEG + caméra externe)