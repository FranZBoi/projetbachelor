#!/usr/bin/env python3
"""
Calibration empirique du decalage angulaire entre la camera et le LiDAR.

Principe : la carte de profondeur fournit une distance de reference a la
personne. On balaie tous les decalages angulaires possibles et on retient
celui qui minimise l'ecart median entre la distance LiDAR et la distance
par profondeur. Le minimum de la courbe donne le decalage reel.

Une seule passe MediaPipe est effectuee ; les scans sont mis en cache,
puis le balayage est purement numerique.

Usage :
    python3 calibrer_lidar.py /bags/01_deplacement_test
"""

import argparse
import math
import os
import statistics
import sys

import cv2
import numpy as np

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_bag import (  # noqa: E402
    LM_HANCHE_D,
    LM_HANCHE_G,
    TOPIC_COULEUR,
    TOPIC_INFO,
    TOPIC_PROFONDEUR,
    TOPIC_SCAN,
    azimut_depuis_pixel,
    decoder_couleur,
    decoder_profondeur,
    distance_profondeur,
    mp_pose,
    ouvrir_bag,
    point_ancrage,
)

SECTEUR_DEG = 5.0
PAS_BALAYAGE_DEG = 1.0


def distance_dans_secteur(portees, angle_min, angle_increment,
                          range_min, range_max, angle_cible):
    """Mediane des mesures valides dans un secteur centre sur angle_cible."""
    n = portees.size
    centre = int(round((angle_cible - angle_min) / angle_increment))
    demi = max(1, int(round(math.radians(SECTEUR_DEG) / abs(angle_increment))))
    indices = [(centre + k) % n for k in range(-demi, demi + 1)]
    ech = portees[indices]
    masque = np.isfinite(ech) & (ech > max(range_min, 0.05)) & (ech < range_max)
    if not masque.any():
        return None
    return float(np.median(ech[masque]))


def main():
    parseur = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag", help="repertoire du rosbag")
    parseur.add_argument("--max-echantillons", type=int, default=400,
                         help="nombre max d'images retenues (limite la memoire)")
    args = parseur.parse_args()

    lecteur, types = ouvrir_bag(args.bag)
    for requis in (TOPIC_COULEUR, TOPIC_PROFONDEUR, TOPIC_SCAN):
        if requis not in types:
            sys.exit(f"Topic requis absent du bag : {requis}\n"
                     "La calibration a besoin de la profondeur ET du LiDAR.")

    classes = {nom: get_message(typ) for nom, typ in types.items()}
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    derniere_profondeur = None
    dernier_scan = None
    fx = cx = None
    echantillons = []

    print("Passe 1 : detection et mise en cache des scans...")
    while lecteur.has_next() and len(echantillons) < args.max_echantillons:
        topic, donnees, _ = lecteur.read_next()

        if topic == TOPIC_INFO and fx is None:
            info = deserialize_message(donnees, classes[topic])
            fx, cx = info.k[0], info.k[2]
            continue
        if topic == TOPIC_PROFONDEUR:
            derniere_profondeur = decoder_profondeur(
                deserialize_message(donnees, classes[topic]))
            continue
        if topic == TOPIC_SCAN:
            dernier_scan = deserialize_message(donnees, classes[topic])
            continue
        if topic != TOPIC_COULEUR or dernier_scan is None:
            continue

        image = decoder_couleur(deserialize_message(donnees, classes[topic]))
        if image is None:
            continue
        hauteur, largeur = image.shape[:2]
        if fx is None:
            fx = (largeur / 2.0) / math.tan(math.radians(30.0))
            cx = largeur / 2.0

        res = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks is None:
            continue
        lm = res.pose_landmarks.landmark

        # On ne garde que les images ou le bassin est franchement visible :
        # ce sont celles ou l'ancre est la plus fiable.
        if lm[LM_HANCHE_G].visibility < 0.7 or lm[LM_HANCHE_D].visibility < 0.7:
            continue
        ancre = point_ancrage(lm, largeur, hauteur)
        if ancre is None:
            continue

        u, v, _ = ancre
        d_prof = distance_profondeur(derniere_profondeur, u, v, largeur, hauteur)
        if d_prof is None or not (0.5 < d_prof < 6.0):
            continue

        echantillons.append({
            "azimut": azimut_depuis_pixel(u, fx, cx),
            "d_prof": d_prof,
            "portees": np.asarray(dernier_scan.ranges, dtype=np.float32),
            "angle_min": dernier_scan.angle_min,
            "angle_increment": dernier_scan.angle_increment,
            "range_min": dernier_scan.range_min,
            "range_max": dernier_scan.range_max,
        })

    pose.close()
    print(f"  {len(echantillons)} echantillons exploitables retenus.\n")
    if len(echantillons) < 20:
        sys.exit("Trop peu d'echantillons pour calibrer. Refaire un bag "
                 "avec la personne bien visible et le bassin dans le champ.")

    print("Passe 2 : balayage des decalages angulaires...")
    resultats = []
    for deg in np.arange(-180.0, 180.0, PAS_BALAYAGE_DEG):
        decalage = math.radians(deg)
        erreurs = []
        for e in echantillons:
            d_lidar = distance_dans_secteur(
                e["portees"], e["angle_min"], e["angle_increment"],
                e["range_min"], e["range_max"], e["azimut"] + decalage)
            if d_lidar is not None:
                erreurs.append(abs(d_lidar - e["d_prof"]))
        if len(erreurs) >= len(echantillons) * 0.5:
            resultats.append((deg, statistics.median(erreurs), len(erreurs)))

    if not resultats:
        sys.exit("Aucun decalage ne produit assez de mesures LiDAR valides.")

    resultats.sort(key=lambda r: r[1])

    print("\n" + "=" * 62)
    print("MEILLEURS DECALAGES (ecart median profondeur/LiDAR)")
    print("=" * 62)
    print(f"{'decalage':>10} {'ecart median':>14} {'n mesures':>12}")
    for deg, err, n in resultats[:10]:
        print(f"{deg:>9.0f}° {err:>13.3f} m {n:>12}")

    meilleur_deg, meilleur_err, _ = resultats[0]
    print("\n" + "-" * 62)
    print(f"Decalage retenu : {meilleur_deg:.0f}°  "
          f"({math.radians(meilleur_deg):+.4f} rad)")
    print(f"Ecart median residuel : {meilleur_err:.3f} m")

    pires = max(resultats, key=lambda r: r[1])
    print(f"A titre de comparaison, le pire decalage donne {pires[1]:.3f} m "
          f"a {pires[0]:.0f}°.")
    print("\nA reporter dans analyse_bag.py :")
    print(f"    LIDAR_DECALAGE_RAD = math.radians({meilleur_deg:.0f})")
    print("-" * 62)
    print("\nLecture : un ecart residuel de 0.10 a 0.30 m est attendu "
          "(le LiDAR vise les chevilles,\nla profondeur le bassin). "
          "Au-dela de 0.50 m, la geometrie du montage ou l'hypothese\n"
          "d'alignement vertical chevilles/bassin est a revoir.")


if __name__ == "__main__":
    main()
