#!/usr/bin/env python3
"""
Analyse hors ligne d'un bag de gestes.

Rejoue un enregistrement dans les conditions exactes du noeud temps reel :
detection de personne pour le recadrage, agrandissement de la vignette,
CLAHE, puis MediaPipe Hands et classification.

La detection de personne est ici assuree par MediaPipe Pose plutot que par
YOLO, afin que le script tourne dans le conteneur MediaPipe sans dependre
d'Ultralytics. Le recadrage qui en resulte est equivalent : seul le centre
et la largeur du buste importent.

Sorties :
  - <sortie>/apercu.mp4  : video annotee (vignette, squelette, geste)
  - <sortie>/mesures.csv : une ligne par image
  - un resume par tranche de distance

Ce que la mesure etablit
------------------------
La portee utile de la commande gestuelle, en fonction de la distance et des
conditions d'eclairage. En comparant deux bags tournes dans des conditions
differentes, on isole l'effet de l'eclairage a geste et distance egaux.

Usage :
    python3 mesure_gestes.py /bags/06_gestes_bon_eclairage
    python3 mesure_gestes.py /bags/05_gestes --sans-clahe
    python3 mesure_gestes.py /bags/05_gestes --sortie /resultats/05_gestes
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TOPIC_COULEUR = "/camera/color/image_raw/compressed"
TOPIC_INFO = "/camera/color/camera_info"
TOPIC_SCAN = "/scan"

FOV_HORIZONTAL_DEG = 60.0
LIDAR_DECALAGE_RAD = math.radians(180)
LIDAR_AVANCE_M = 0.036
LARGEUR_BUSTE_M = 0.50

# Landmarks Pose utilises pour le recadrage
LM_EPAULE_G, LM_EPAULE_D = 11, 12
LM_HANCHE_G, LM_HANCHE_D = 23, 24

# Landmarks Hands
POIGNET = 0
BASE_MAJEUR = 9
INDEX = (8, 6, 5)
MAJEUR = (12, 10, 9)
ANNULAIRE = (16, 14, 13)
AURICULAIRE = (20, 18, 17)
DOIGTS_LONGS = (INDEX, MAJEUR, ANNULAIRE, AURICULAIRE)

AUCUN = ""
STOP = "STOP"
SUIVRE = "SUIVRE"


# ----------------------------------------------------------------------------
# CLASSIFICATION
# ----------------------------------------------------------------------------


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def doigt_tendu(reperes, doigt, marge=1.05):
    extremite, articulation, _ = doigt
    poignet = reperes[POIGNET]
    return (_dist(reperes[extremite], poignet)
            > marge * _dist(reperes[articulation], poignet))


def verticalite_paume(reperes):
    poignet = reperes[POIGNET]
    base = reperes[BASE_MAJEUR]
    dx = base.x - poignet.x
    dy = base.y - poignet.y
    norme = math.hypot(dx, dy)
    return 0.0 if norme < 1e-6 else -dy / norme


def classifier(reperes, seuil_orientation=0.7, n_doigts_min=3):
    """Renvoie (geste, n_doigts_tendus, verticalite)."""
    n_tendus = sum(doigt_tendu(reperes, d) for d in DOIGTS_LONGS)
    vert = verticalite_paume(reperes)

    if n_tendus < n_doigts_min:
        return AUCUN, n_tendus, vert
    if vert >= seuil_orientation:
        return STOP, n_tendus, vert
    if vert <= -seuil_orientation:
        return SUIVRE, n_tendus, vert
    return AUCUN, n_tendus, vert


# ----------------------------------------------------------------------------
# DISTANCE
# ----------------------------------------------------------------------------


def focale_par_defaut(largeur):
    return (largeur / 2.0) / math.tan(math.radians(FOV_HORIZONTAL_DEG / 2.0))


def azimut_depuis_pixel(u, fx, cx):
    return -math.atan2(u - cx, fx)


def distance_lidar(scan, secteur, tolerance=0.30, min_points=2):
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
    masque = (np.isfinite(ech) & (ech > max(scan.range_min, 0.05))
              & (ech < scan.range_max))
    valides = ech[masque]
    if valides.size == 0:
        return None
    plus_proche = float(np.min(valides))
    groupe = valides[valides <= plus_proche + tolerance]
    if groupe.size < min_points:
        return None
    return float(np.median(groupe)) + LIDAR_AVANCE_M


# ----------------------------------------------------------------------------
# LECTURE
# ----------------------------------------------------------------------------


def ouvrir_bag(chemin):
    lecteur = SequentialReader()
    lecteur.open(
        StorageOptions(uri=chemin, storage_id="sqlite3"),
        ConverterOptions(input_serialization_format="cdr",
                         output_serialization_format="cdr"),
    )
    return lecteur, {t.name: t.type for t in lecteur.get_all_topics_and_types()}


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag")
    parseur.add_argument("--sortie", default=None)
    parseur.add_argument("--facteur-recadrage", type=float, default=3.0)
    parseur.add_argument("--decalage-haut", type=float, default=0.5)
    parseur.add_argument("--taille-traitement", type=int, default=384)
    parseur.add_argument("--seuil-detection", type=float, default=0.55)
    parseur.add_argument("--seuil-orientation", type=float, default=0.7)
    parseur.add_argument("--n-doigts-min", type=int, default=3)
    parseur.add_argument("--clahe-clip", type=float, default=2.5)
    parseur.add_argument("--sans-clahe", action="store_true",
                         help="desactive CLAHE, pour mesurer son apport")
    parseur.add_argument("--sans-recadrage", action="store_true",
                         help="traite l'image entiere, pour mesurer "
                              "l'apport du recadrage")
    parseur.add_argument("--fps", type=float, default=30.0)
    parseur.add_argument("--sans-video", action="store_true")
    args = parseur.parse_args()

    if not os.path.isdir(args.bag):
        sys.exit(f"Repertoire introuvable : {args.bag}")
    sortie = args.sortie or (args.bag.rstrip("/") + "_gestes")
    os.makedirs(sortie, exist_ok=True)

    lecteur, types = ouvrir_bag(args.bag)
    if TOPIC_COULEUR not in types:
        sys.exit(f"Topic couleur absent : {TOPIC_COULEUR}")
    a_scan = TOPIC_SCAN in types
    if not a_scan:
        print(f"Avertissement : {TOPIC_SCAN} absent, "
              "les distances ne seront pas renseignees.")

    classes = {nom: get_message(typ) for nom, typ in types.items()}

    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    mains = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2, model_complexity=0,
        min_detection_confidence=args.seuil_detection,
        min_tracking_confidence=0.5)

    clahe = (None if args.sans_clahe
             else cv2.createCLAHE(clipLimit=args.clahe_clip, tileGridSize=(8, 8)))

    videographe = None
    chemin_video = os.path.join(sortie, "apercu.mp4")
    chemin_csv = os.path.join(sortie, "mesures.csv")

    fx = cx = None
    dernier_scan = None
    t0_bag = None

    n_images = 0
    n_personne = 0
    n_main = 0
    durees_ms = []
    lignes = []

    fichier = open(chemin_csv, "w", newline="")
    plume = csv.writer(fichier)
    plume.writerow(["t_s", "personne", "distance_m", "main_detectee",
                    "n_doigts", "verticalite", "geste", "ms"])

    print("Traitement en cours...")
    debut = time.time()

    while lecteur.has_next():
        topic, donnees, t_ns = lecteur.read_next()

        if topic == TOPIC_INFO and fx is None:
            info = deserialize_message(donnees, classes[topic])
            fx, cx = info.k[0], info.k[2]
            continue
        if topic == TOPIC_SCAN:
            dernier_scan = deserialize_message(donnees, classes[topic])
            continue
        if topic != TOPIC_COULEUR:
            continue

        msg = deserialize_message(donnees, classes[topic])
        image = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        if image is None:
            continue

        if t0_bag is None:
            t0_bag = t_ns
        t_rel = (t_ns - t0_bag) / 1e9
        hauteur, largeur = image.shape[:2]
        if fx is None:
            fx = focale_par_defaut(largeur)
            cx = largeur / 2.0

        n_images += 1

        # -- localisation de la personne, pour le recadrage ----------------
        res_pose = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boite = None
        distance = None

        if res_pose.pose_landmarks is not None:
            lm = res_pose.pose_landmarks.landmark
            visibles = [i for i in (LM_HANCHE_G, LM_HANCHE_D,
                                    LM_EPAULE_G, LM_EPAULE_D)
                        if lm[i].visibility >= 0.5]
            if len(visibles) >= 2:
                n_personne += 1
                us = [lm[i].x * largeur for i in visibles]
                vs = [lm[i].y * hauteur for i in visibles]
                u_c = sum(us) / len(us)
                v_c = sum(vs) / len(vs)

                if a_scan:
                    marge = math.radians(2.0)
                    a1 = azimut_depuis_pixel(min(us), fx, cx)
                    a2 = azimut_depuis_pixel(max(us), fx, cx)
                    distance = distance_lidar(
                        dernier_scan,
                        (min(a1, a2) - marge, max(a1, a2) + marge))

                if not args.sans_recadrage and distance:
                    largeur_buste = fx * LARGEUR_BUSTE_M / distance
                    cote = int(round(args.facteur_recadrage * largeur_buste))
                    cote = max(96, min(cote, max(largeur, hauteur)))
                    centre_y = int(round(v_c - args.decalage_haut * largeur_buste))
                    x0 = max(0, int(u_c) - cote // 2)
                    y0 = max(0, centre_y - cote // 2)
                    x1 = min(largeur, x0 + cote)
                    y1 = min(hauteur, y0 + cote)
                    x0 = max(0, x1 - cote)
                    y0 = max(0, y1 - cote)
                    if x1 - x0 >= 64 and y1 - y0 >= 64:
                        boite = (x0, y0, x1, y1)

        # -- vignette -------------------------------------------------------
        if boite is not None:
            x0, y0, x1, y1 = boite
            vignette = image[y0:y1, x0:x1]
        else:
            x0 = y0 = 0
            vignette = image

        h_v, l_v = vignette.shape[:2]
        echelle = args.taille_traitement / max(h_v, l_v)
        if echelle > 1.0:
            vignette = cv2.resize(vignette, None, fx=echelle, fy=echelle,
                                  interpolation=cv2.INTER_CUBIC)
        else:
            echelle = 1.0

        if clahe is not None:
            lab = cv2.cvtColor(vignette, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            vignette = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # -- mains -----------------------------------------------------------
        t_inf = time.perf_counter()
        res_mains = mains.process(cv2.cvtColor(vignette, cv2.COLOR_BGR2RGB))
        ms = (time.perf_counter() - t_inf) * 1000.0
        durees_ms.append(ms)

        geste = AUCUN
        n_doigts = ""
        vert = ""
        main_vue = 0

        if res_mains.multi_hand_landmarks:
            n_main += 1
            main_vue = 1
            meilleure = max(res_mains.multi_hand_landmarks,
                            key=lambda m: math.hypot(
                                max(r.x for r in m.landmark)
                                - min(r.x for r in m.landmark),
                                max(r.y for r in m.landmark)
                                - min(r.y for r in m.landmark)))
            geste, nd, vt = classifier(meilleure.landmark,
                                       args.seuil_orientation,
                                       args.n_doigts_min)
            n_doigts = nd
            vert = f"{vt:.3f}"

        plume.writerow([f"{t_rel:.3f}", 1 if boite or res_pose.pose_landmarks else 0,
                        f"{distance:.3f}" if distance else "",
                        main_vue, n_doigts, vert, geste, f"{ms:.1f}"])
        lignes.append({"t": t_rel, "d": distance, "main": main_vue,
                       "geste": geste})

        # -- video -----------------------------------------------------------
        if not args.sans_video:
            if boite is not None:
                cv2.rectangle(image, (boite[0], boite[1]),
                              (boite[2], boite[3]), (120, 120, 200), 1)
            if res_mains.multi_hand_landmarks:
                for m in res_mains.multi_hand_landmarks:
                    pts = [(int(round(x0 + r.x * vignette.shape[1] / echelle)),
                            int(round(y0 + r.y * vignette.shape[0] / echelle)))
                           for r in m.landmark]
                    for a, b in mp.solutions.hands.HAND_CONNECTIONS:
                        cv2.line(image, pts[a], pts[b], (200, 200, 60), 1)
                    for pt in pts:
                        cv2.circle(image, pt, 2, (60, 220, 255), -1)

            bandeau = image.copy()
            cv2.rectangle(bandeau, (0, 0), (largeur, 44), (0, 0, 0), -1)
            cv2.addWeighted(bandeau, 0.55, image, 0.45, 0, image)
            couleur = {STOP: (0, 120, 255), SUIVRE: (0, 255, 120),
                       AUCUN: (170, 170, 170)}[geste]
            txt_d = f"{distance:.2f} m" if distance else "-- m"
            cv2.putText(image, f"{geste or 'aucun'}   d={txt_d}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2)
            cv2.putText(image, f"t={t_rel:5.1f}s  main={'oui' if main_vue else 'non'}",
                        (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                        (200, 200, 200), 1)

            if videographe is None:
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                videographe = cv2.VideoWriter(chemin_video, codec, args.fps,
                                              (largeur, hauteur))
            videographe.write(image)

        if n_images % 100 == 0:
            print(f"  {n_images} images...")

    fichier.close()
    if videographe is not None:
        videographe.release()
    pose.close()
    mains.close()

    # ------------------------------------------------------------------
    # RESUME
    # ------------------------------------------------------------------
    ecoule = time.time() - debut
    print("\n" + "=" * 72)
    print(f"RESUME — {os.path.basename(args.bag.rstrip('/'))}")
    print("=" * 72)
    print(f"CLAHE      : {'desactive' if clahe is None else f'clip={args.clahe_clip}'}")
    print(f"Recadrage  : {'desactive' if args.sans_recadrage else 'actif'}")
    print(f"Images     : {n_images}")
    if n_images:
        print(f"Personne detectee : {n_personne} "
              f"({100.0 * n_personne / n_images:.1f} %)")
        print(f"Main detectee     : {n_main} "
              f"({100.0 * n_main / n_images:.1f} %)")
    if durees_ms:
        moy = statistics.mean(durees_ms)
        print(f"Inference Hands   : {moy:.1f} ms ({1000.0 / moy:.1f} FPS)")

    # -- par tranche de distance ---------------------------------------
    tranches = [(0.5, 1.5, "~1 m"), (1.5, 2.5, "~2 m"),
                (2.5, 3.5, "~3 m"), (3.5, 5.0, "~4 m")]
    print("\nDetection et classification par distance")
    print("-" * 72)
    print(f"{'tranche':>10} {'images':>8} {'main vue':>12} "
          f"{'STOP':>8} {'SUIVRE':>8} {'aucun':>8}")
    print("-" * 72)
    for bas, haut, libelle in tranches:
        sel = [l for l in lignes if l["d"] and bas <= l["d"] < haut]
        if len(sel) < 5:
            continue
        n_m = sum(l["main"] for l in sel)
        c = Counter(l["geste"] for l in sel)
        print(f"{libelle:>10} {len(sel):>8} "
              f"{n_m:>5} ({100.0 * n_m / len(sel):>3.0f}%) "
              f"{c[STOP]:>8} {c[SUIVRE]:>8} {c[AUCUN]:>8}")

    sans_distance = [l for l in lignes if not l["d"]]
    if sans_distance:
        print(f"\n{len(sans_distance)} images sans distance exploitable "
              "(non classees par tranche).")

    print(f"\nDuree du traitement : {ecoule:.1f} s")
    print(f"CSV   : {chemin_csv}")
    if not args.sans_video:
        print(f"Video : {chemin_video}")
    print("\nLecture : le taux de main vue mesure la PORTEE de detection ;")
    print("la repartition STOP / SUIVRE / aucun mesure la fiabilite de la")
    print("CLASSIFICATION une fois la main detectee. Les deux se degradent")
    print("pour des raisons differentes.")


if __name__ == "__main__":
    main()
