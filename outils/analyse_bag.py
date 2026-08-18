#!/usr/bin/env python3
"""
Analyse hors ligne d'un rosbag enregistre sur le ROSbot 2 Pro.  (version 2)

Pour chaque image couleur :
  - detection de personne par MediaPipe Pose
  - point d'ancrage = milieu des hanches (repli : epaules, puis nez)
  - distance estimee par la carte de profondeur (si presente dans le bag)
  - distance estimee par le LiDAR, dans un secteur angulaire deduit de
    l'empreinte de la cible dans l'image

Sorties :
  - <sortie>/apercu.mp4  : video annotee (squelette, ancre, distances)
  - <sortie>/mesures.csv : une ligne par image couleur
  - un resume chiffre affiche en fin d'execution

Changements par rapport a la version 1 :
  - decalage angulaire LiDAR pris dans l'URDF (180 deg) et non plus estime
  - secteur d'echantillonnage LiDAR adaptatif au lieu d'un +/-5 deg fixe
  - correction du decalage longitudinal LiDAR / camera (3.6 cm)
  - statistiques d'ecart calculees aussi sur la plage utile 0.5-3.0 m

Usage :
    python3 analyse_bag.py /bags/01_deplacement_test
    python3 analyse_bag.py /bags/01_deplacement_test --sortie /bags/resultats_01
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time

import cv2
import numpy as np

import mediapipe as mp
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

# ----------------------------------------------------------------------------
# PARAMETRES
# ----------------------------------------------------------------------------

TOPIC_COULEUR = "/camera/color/image_raw/compressed"
TOPIC_INFO = "/camera/color/camera_info"
TOPIC_PROFONDEUR = "/camera/depth/image_raw"
TOPIC_SCAN = "/scan"

# Rotation entre le repere du LiDAR et celui du robot.
# Valeur lue dans /tf_static : slamtec_rplidar_a2_link -> laser, lacet 180 deg.
# C'est la geometrie declaree du montage, pas une estimation empirique.
LIDAR_DECALAGE_RAD = math.radians(180)

# Decalage longitudinal entre le LiDAR et le centre optique couleur, obtenu
# en composant les transformations URDF dans base_link :
#   laser                       x = +0.020 m
#   camera_color_optical_frame  x = -0.016 m
# Le LiDAR est donc 3.6 cm en avant et lit d'autant moins.
LIDAR_AVANCE_M = 0.036

# Marge angulaire ajoutee de part et d'autre de l'empreinte de la cible (deg).
LIDAR_MARGE_DEG = 2.0

# Ecart max au point le plus proche pour appartenir au meme groupe (m).
LIDAR_TOLERANCE_GROUPE = 0.30

# Nombre minimal de faisceaux pour valider un groupe (rejette les artefacts).
LIDAR_MIN_POINTS = 2

# Demi-cote de la fenetre carree echantillonnee dans la carte de profondeur (px).
PROFONDEUR_FENETRE = 5

# Plage sur laquelle la carte de profondeur reste une reference credible (m).
# Au-dela, l'Astra devient trop bruitee pour servir de comparaison.
PLAGE_UTILE = (0.5, 3.0)

# Seuil de visibilite d'un landmark MediaPipe pour etre juge exploitable.
SEUIL_VISIBILITE = 0.5

# Indices des landmarks MediaPipe Pose utilises.
LM_NEZ = 0
LM_EPAULE_G, LM_EPAULE_D = 11, 12
LM_HANCHE_G, LM_HANCHE_D = 23, 24

# ----------------------------------------------------------------------------
# LECTURE DU BAG
# ----------------------------------------------------------------------------


def ouvrir_bag(chemin):
    """Ouvre un rosbag2 sqlite3 et renvoie (reader, dict topic -> type)."""
    lecteur = SequentialReader()
    lecteur.open(
        StorageOptions(uri=chemin, storage_id="sqlite3"),
        ConverterOptions(input_serialization_format="cdr",
                         output_serialization_format="cdr"),
    )
    types = {t.name: t.type for t in lecteur.get_all_topics_and_types()}
    return lecteur, types


def decoder_couleur(msg):
    """CompressedImage -> image BGR."""
    tampon = np.frombuffer(msg.data, dtype=np.uint8)
    return cv2.imdecode(tampon, cv2.IMREAD_COLOR)


def decoder_profondeur(msg):
    """Image 16UC1 -> tableau uint16 en millimetres."""
    if msg.encoding not in ("16UC1", "mono16"):
        return None
    brut = np.frombuffer(msg.data, dtype=np.uint16)
    return brut.reshape(msg.height, msg.width)


# ----------------------------------------------------------------------------
# ESTIMATION DE DISTANCE
# ----------------------------------------------------------------------------


def distance_profondeur(carte, u, v, largeur_couleur, hauteur_couleur):
    """Mediane des valeurs valides dans une fenetre centree sur (u, v).

    Les coordonnees sont exprimees dans le repere de l'image couleur et
    remises a l'echelle si la profondeur a une resolution differente.
    Renvoie une distance en metres, ou None.
    """
    if carte is None:
        return None

    hauteur_p, largeur_p = carte.shape
    ud = int(round(u * largeur_p / largeur_couleur))
    vd = int(round(v * hauteur_p / hauteur_couleur))

    u0, u1 = max(0, ud - PROFONDEUR_FENETRE), min(largeur_p, ud + PROFONDEUR_FENETRE + 1)
    v0, v1 = max(0, vd - PROFONDEUR_FENETRE), min(hauteur_p, vd + PROFONDEUR_FENETRE + 1)
    if u0 >= u1 or v0 >= v1:
        return None

    fenetre = carte[v0:v1, u0:u1].astype(np.float32)
    valides = fenetre[(fenetre > 0) & np.isfinite(fenetre)]
    if valides.size == 0:
        return None

    return float(np.median(valides)) / 1000.0


def azimut_depuis_pixel(u, fx, cx):
    """Convertit une abscisse image en azimut robot (rad, positif vers la gauche)."""
    return -math.atan2(u - cx, fx)


def secteur_cible(landmarks, largeur, fx, cx):
    """Etendue angulaire de la cible, deduite de son empreinte dans l'image.

    Un secteur angulaire fixe couvre une largeur reelle proportionnelle a la
    distance : +/-5 deg font 0.17 m a 1 m mais 0.61 m a 3.5 m, et finissent
    par englober l'arriere-plan. En partant de l'ecartement des hanches (ou
    des epaules), le secteur se met a l'echelle tout seul.

    Renvoie (azimut_min, azimut_max) en radians, ou None.
    """
    for gauche, droite in ((LM_HANCHE_G, LM_HANCHE_D),
                           (LM_EPAULE_G, LM_EPAULE_D)):
        if (landmarks[gauche].visibility >= SEUIL_VISIBILITE
                and landmarks[droite].visibility >= SEUIL_VISIBILITE):
            ug = landmarks[gauche].x * largeur
            ud = landmarks[droite].x * largeur
            a1 = azimut_depuis_pixel(min(ug, ud), fx, cx)
            a2 = azimut_depuis_pixel(max(ug, ud), fx, cx)
            marge = math.radians(LIDAR_MARGE_DEG)
            return min(a1, a2) - marge, max(a1, a2) + marge
    return None


def distance_lidar(scan, secteur):
    """Distance au groupe de points le plus proche dans le secteur donne.

    Le secteur couvre l'empreinte de la cible ; on y isole le groupe de
    faisceaux le plus proche, qui correspond aux jambes, plutot que de
    prendre une mediane brute qui basculerait sur le mur d'arriere-plan.
    Renvoie une distance en metres, ou None.
    """
    if scan is None or secteur is None or scan.angle_increment == 0.0:
        return None

    portees = np.asarray(scan.ranges, dtype=np.float32)
    n = portees.size
    if n == 0:
        return None

    a_min = secteur[0] + LIDAR_DECALAGE_RAD
    a_max = secteur[1] + LIDAR_DECALAGE_RAD

    i_min = int(math.floor((a_min - scan.angle_min) / scan.angle_increment))
    i_max = int(math.ceil((a_max - scan.angle_min) / scan.angle_increment))
    if i_max < i_min:
        i_min, i_max = i_max, i_min
    if i_max - i_min > n:
        return None

    ech = portees[[i % n for i in range(i_min, i_max + 1)]]
    masque = (
        np.isfinite(ech)
        & (ech > max(scan.range_min, 0.05))
        & (ech < scan.range_max)
    )
    valides = ech[masque]
    if valides.size == 0:
        return None

    plus_proche = float(np.min(valides))
    groupe = valides[valides <= plus_proche + LIDAR_TOLERANCE_GROUPE]
    if groupe.size < LIDAR_MIN_POINTS:
        return None

    # Le LiDAR est monte 3.6 cm devant le centre optique couleur (URDF) :
    # il lit d'autant moins que la camera pour une meme cible.
    return float(np.median(groupe)) + LIDAR_AVANCE_M


# ----------------------------------------------------------------------------
# DETECTION
# ----------------------------------------------------------------------------


def point_ancrage(landmarks, largeur, hauteur):
    """Choisit un point d'ancrage stable et renvoie (u, v, origine).

    Priorite aux hanches (centre de masse approximatif, peu sensible aux bras).
    Repli sur les epaules quand la personne est trop proche pour que le bassin
    reste dans le champ, puis sur le nez en dernier recours.
    """
    def visible(i):
        return landmarks[i].visibility >= SEUIL_VISIBILITE

    def milieu(a, b, nom):
        u = (landmarks[a].x + landmarks[b].x) / 2.0 * largeur
        v = (landmarks[a].y + landmarks[b].y) / 2.0 * hauteur
        return int(round(u)), int(round(v)), nom

    if visible(LM_HANCHE_G) and visible(LM_HANCHE_D):
        return milieu(LM_HANCHE_G, LM_HANCHE_D, "hanches")
    if visible(LM_EPAULE_G) and visible(LM_EPAULE_D):
        return milieu(LM_EPAULE_G, LM_EPAULE_D, "epaules")
    if visible(LM_NEZ):
        u = landmarks[LM_NEZ].x * largeur
        v = landmarks[LM_NEZ].y * hauteur
        return int(round(u)), int(round(v)), "nez"
    return None


# ----------------------------------------------------------------------------
# ANNOTATION
# ----------------------------------------------------------------------------

mp_pose = mp.solutions.pose
mp_dessin = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def annoter(image, resultats, ancre, secteur, d_prof, d_lidar, azimut, ms_inference):
    """Dessine le squelette, l'ancre, le secteur LiDAR et les mesures."""
    hauteur, largeur = image.shape[:2]

    cv2.line(image, (largeur // 2, 0), (largeur // 2, hauteur), (90, 90, 90), 1)

    if resultats.pose_landmarks is not None:
        mp_dessin.draw_landmarks(
            image,
            resultats.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
        )

    bandeau = image.copy()
    cv2.rectangle(bandeau, (0, 0), (largeur, 46), (0, 0, 0), -1)
    cv2.addWeighted(bandeau, 0.55, image, 0.45, 0, image)

    if ancre is None:
        cv2.putText(image, "AUCUNE DETECTION", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
    else:
        u, v, origine = ancre
        cv2.drawMarker(image, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.line(image, (largeur // 2, v), (u, v), (255, 255, 0), 1)

        largeur_deg = 0.0
        if secteur is not None:
            largeur_deg = math.degrees(secteur[1] - secteur[0])

        txt_prof = f"{d_prof:.2f} m" if d_prof is not None else "--"
        txt_lidar = f"{d_lidar:.2f} m" if d_lidar is not None else "--"
        cv2.putText(image,
                    f"ancre={origine}  az={math.degrees(azimut):+.1f}deg"
                    f"  sect={largeur_deg:.0f}deg",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
        cv2.putText(image, f"profondeur={txt_prof}   lidar={txt_lidar}",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)

    cv2.putText(image, f"{ms_inference:.0f} ms", (largeur - 70, hauteur - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    return image


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------


def main():
    parseur = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag", help="repertoire du rosbag")
    parseur.add_argument("--sortie", default=None,
                         help="repertoire de sortie (defaut : <bag>_analyse)")
    parseur.add_argument("--fps", type=float, default=30.0,
                         help="cadence de la video de sortie")
    parseur.add_argument("--complexite", type=int, default=1, choices=[0, 1, 2],
                         help="model_complexity de MediaPipe Pose (0 = lite)")
    args = parseur.parse_args()

    if not os.path.isdir(args.bag):
        sys.exit(f"Repertoire introuvable : {args.bag}")

    sortie = args.sortie or (args.bag.rstrip("/") + "_analyse")
    os.makedirs(sortie, exist_ok=True)

    lecteur, types = ouvrir_bag(args.bag)
    print("Topics presents dans le bag :")
    for nom, typ in sorted(types.items()):
        print(f"  {nom}  ({typ})")

    if TOPIC_COULEUR not in types:
        sys.exit(f"\nTopic couleur absent : {TOPIC_COULEUR}")

    a_profondeur = TOPIC_PROFONDEUR in types
    a_scan = TOPIC_SCAN in types
    if not a_profondeur:
        print(f"\nAvertissement : {TOPIC_PROFONDEUR} absent, "
              "distance profondeur desactivee.")
    if not a_scan:
        print(f"\nAvertissement : {TOPIC_SCAN} absent, distance LiDAR desactivee.")

    classes = {nom: get_message(typ) for nom, typ in types.items()}

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=args.complexite,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    videographe = None
    chemin_video = os.path.join(sortie, "apercu.mp4")
    chemin_csv = os.path.join(sortie, "mesures.csv")

    derniere_profondeur = None
    dernier_scan = None
    fx = cx = None

    n_images = 0
    n_detections = 0
    durees_ms = []
    ecarts = []
    ecarts_utiles = []
    signes_utiles = []
    t0_bag = None

    fichier_csv = open(chemin_csv, "w", newline="")
    plume = csv.writer(fichier_csv)
    plume.writerow(["t_s", "detecte", "origine_ancre", "u", "v",
                    "azimut_deg", "secteur_deg",
                    "d_profondeur_m", "d_lidar_m", "ms_inference"])

    print("\nTraitement en cours...")
    debut = time.time()

    while lecteur.has_next():
        topic, donnees, t_ns = lecteur.read_next()

        if topic == TOPIC_INFO and fx is None:
            info = deserialize_message(donnees, classes[topic])
            fx, cx = info.k[0], info.k[2]
            continue

        if topic == TOPIC_PROFONDEUR:
            msg = deserialize_message(donnees, classes[topic])
            derniere_profondeur = decoder_profondeur(msg)
            continue

        if topic == TOPIC_SCAN:
            dernier_scan = deserialize_message(donnees, classes[topic])
            continue

        if topic != TOPIC_COULEUR:
            continue

        msg = deserialize_message(donnees, classes[topic])
        image = decoder_couleur(msg)
        if image is None:
            continue

        if t0_bag is None:
            t0_bag = t_ns
        t_rel = (t_ns - t0_bag) / 1e9

        hauteur, largeur = image.shape[:2]
        if fx is None:
            # Repli si camera_info n'a pas encore ete lu : focale approchee
            # pour un champ horizontal de 60 degres.
            fx = (largeur / 2.0) / math.tan(math.radians(30.0))
            cx = largeur / 2.0

        t_inf = time.perf_counter()
        resultats = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ms = (time.perf_counter() - t_inf) * 1000.0
        durees_ms.append(ms)

        ancre = None
        secteur = None
        if resultats.pose_landmarks is not None:
            reperes = resultats.pose_landmarks.landmark
            ancre = point_ancrage(reperes, largeur, hauteur)
            secteur = secteur_cible(reperes, largeur, fx, cx)

        d_prof = d_lidar = None
        azimut = 0.0
        origine = ""
        if ancre is not None:
            n_detections += 1
            u, v, origine = ancre
            azimut = azimut_depuis_pixel(u, fx, cx)
            if a_profondeur:
                d_prof = distance_profondeur(derniere_profondeur, u, v,
                                             largeur, hauteur)
            if a_scan:
                d_lidar = distance_lidar(dernier_scan, secteur)
            if d_prof is not None and d_lidar is not None:
                ecarts.append(abs(d_prof - d_lidar))
                if PLAGE_UTILE[0] <= d_prof <= PLAGE_UTILE[1]:
                    ecarts_utiles.append(abs(d_prof - d_lidar))
                    signes_utiles.append(d_lidar - d_prof)

        plume.writerow([
            f"{t_rel:.3f}",
            int(ancre is not None),
            origine,
            ancre[0] if ancre else "",
            ancre[1] if ancre else "",
            f"{math.degrees(azimut):.2f}" if ancre else "",
            f"{math.degrees(secteur[1] - secteur[0]):.2f}" if secteur else "",
            f"{d_prof:.3f}" if d_prof is not None else "",
            f"{d_lidar:.3f}" if d_lidar is not None else "",
            f"{ms:.1f}",
        ])

        annotee = annoter(image, resultats, ancre, secteur,
                          d_prof, d_lidar, azimut, ms)

        if videographe is None:
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            videographe = cv2.VideoWriter(chemin_video, codec, args.fps,
                                          (largeur, hauteur))
        videographe.write(annotee)

        n_images += 1
        if n_images % 100 == 0:
            print(f"  {n_images} images...")

    fichier_csv.close()
    if videographe is not None:
        videographe.release()
    pose.close()

    # ------------------------------------------------------------------
    # RESUME
    # ------------------------------------------------------------------
    ecoule = time.time() - debut
    print("\n" + "=" * 64)
    print("RESUME")
    print("=" * 64)
    print(f"Images couleur traitees   : {n_images}")
    if n_images:
        taux = 100.0 * n_detections / n_images
        print(f"Images avec detection     : {n_detections}  ({taux:.1f} %)")
    if durees_ms:
        moy = statistics.mean(durees_ms)
        print(f"Inference MediaPipe       : {moy:.1f} ms en moyenne "
              f"({1000.0 / moy:.1f} FPS theoriques)")
        print(f"                            min {min(durees_ms):.1f} ms / "
              f"max {max(durees_ms):.1f} ms")

    if ecarts:
        print("\nEcart |profondeur - lidar|, toutes distances :")
        print(f"  moyenne {statistics.mean(ecarts):.3f} m   "
              f"mediane {statistics.median(ecarts):.3f} m   n={len(ecarts)}")
    if ecarts_utiles:
        print(f"\nEcart sur la plage utile {PLAGE_UTILE[0]}-{PLAGE_UTILE[1]} m "
              "(profondeur credible) :")
        print(f"  moyenne {statistics.mean(ecarts_utiles):.3f} m   "
              f"mediane {statistics.median(ecarts_utiles):.3f} m   "
              f"n={len(ecarts_utiles)}")
        print(f"  biais signe (lidar - profondeur) : "
              f"mediane {statistics.median(signes_utiles):+.3f} m")
        plus_court = sum(1 for s in signes_utiles if s < 0)
        print(f"  LiDAR plus court que la profondeur : "
              f"{100.0 * plus_court / len(signes_utiles):.1f} % des cas")
    if not ecarts:
        print("\nEcart profondeur/lidar     : non calculable "
              "(une des deux sources manque ou n'a jamais ete valide)")

    print(f"\nDuree totale du traitement : {ecoule:.1f} s")
    print(f"\nVideo  : {chemin_video}")
    print(f"Mesures: {chemin_csv}")


if __name__ == "__main__":
    main()
