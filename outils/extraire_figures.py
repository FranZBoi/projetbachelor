#!/usr/bin/env python3
"""
Extraction d'images de figures a partir d'un bag de gestes.

Produit deux types de sorties.

En mode "recadrage", genere une image en deux parties : a gauche l'image
complete avec le rectangle de recadrage trace, a droite la vignette extraite
et agrandie avec le squelette de la main. Cette vue illustre le mecanisme de
recadrage adaptatif.

En mode "geste", genere des captures simples annotees du geste reconnu, une
par geste demande.

Les images sont enregistrees en PNG, sans compression destructrice, ce qui
convient a une impression.

Usage :
    python3 extraire_figures.py /bags/06_gestes_bon_eclairage \\
        --mode recadrage --instants 12.0 25.0

    python3 extraire_figures.py /bags/06_gestes_bon_eclairage \\
        --mode geste --instants 12.0 25.0 40.0
"""

import argparse
import math
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mesure_gestes import (  # noqa: E402
    LARGEUR_BUSTE_M,
    LM_EPAULE_D,
    LM_EPAULE_G,
    LM_HANCHE_D,
    LM_HANCHE_G,
    STOP,
    SUIVRE,
    TOPIC_COULEUR,
    TOPIC_INFO,
    TOPIC_SCAN,
    azimut_depuis_pixel,
    classifier,
    distance_lidar,
    focale_par_defaut,
    ouvrir_bag,
)


def dessiner_main(image, landmarks, largeur, hauteur, epaisseur=2, rayon=3):
    """Trace le squelette d'une main sur une image, en coordonnees locales."""
    points = [(int(round(r.x * largeur)), int(round(r.y * hauteur)))
              for r in landmarks]
    for a, b in mp.solutions.hands.HAND_CONNECTIONS:
        cv2.line(image, points[a], points[b], (200, 200, 60), epaisseur)
    for pt in points:
        cv2.circle(image, pt, rayon, (60, 220, 255), -1)
    return image


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag")
    parseur.add_argument("--mode", choices=["recadrage", "geste"],
                         default="recadrage")
    parseur.add_argument("--instants", nargs="+", type=float, required=True,
                         help="instants a extraire, en secondes")
    parseur.add_argument("--sortie", default="/resultats/figures")
    parseur.add_argument("--tolerance", type=float, default=0.08)
    parseur.add_argument("--facteur-recadrage", type=float, default=3.0)
    parseur.add_argument("--decalage-haut", type=float, default=0.5)
    parseur.add_argument("--taille-traitement", type=int, default=384)
    parseur.add_argument("--zoom-sortie", type=int, default=3,
                         help="agrandissement final de l'image, pour "
                              "l'impression")
    args = parseur.parse_args()

    os.makedirs(args.sortie, exist_ok=True)

    lecteur, types = ouvrir_bag(args.bag)
    if TOPIC_COULEUR not in types:
        sys.exit(f"Topic couleur absent : {TOPIC_COULEUR}")
    a_scan = TOPIC_SCAN in types
    classes = {nom: get_message(typ) for nom, typ in types.items()}

    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    mains = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     model_complexity=0,
                                     min_detection_confidence=0.55,
                                     min_tracking_confidence=0.5)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    fx = cx = None
    dernier_scan = None
    t0 = None
    restants = list(args.instants)
    produits = 0

    while lecteur.has_next() and restants:
        topic, brut, t_ns = lecteur.read_next()

        if topic == TOPIC_INFO and fx is None:
            info = deserialize_message(brut, classes[topic])
            fx, cx = info.k[0], info.k[2]
            continue
        if topic == TOPIC_SCAN:
            dernier_scan = deserialize_message(brut, classes[topic])
            continue
        if topic != TOPIC_COULEUR:
            continue

        msg = deserialize_message(brut, classes[topic])
        image = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        if image is None:
            continue

        if t0 is None:
            t0 = t_ns
        t = (t_ns - t0) / 1e9

        proches = [c for c in restants if abs(t - c) < args.tolerance]
        if not proches:
            continue

        hauteur, largeur = image.shape[:2]
        if fx is None:
            fx = focale_par_defaut(largeur)
            cx = largeur / 2.0

        # -- localisation de la personne et recadrage ---------------------
        res_pose = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if res_pose.pose_landmarks is None:
            print(f"t={t:.2f}s : aucune personne detectee, image ignoree")
            continue

        lm = res_pose.pose_landmarks.landmark
        visibles = [i for i in (LM_HANCHE_G, LM_HANCHE_D,
                                LM_EPAULE_G, LM_EPAULE_D)
                    if lm[i].visibility >= 0.5]
        if len(visibles) < 2:
            print(f"t={t:.2f}s : personne mal detectee, image ignoree")
            continue

        us = [lm[i].x * largeur for i in visibles]
        vs = [lm[i].y * hauteur for i in visibles]
        u_c, v_c = sum(us) / len(us), sum(vs) / len(vs)

        distance = None
        if a_scan:
            marge = math.radians(2.0)
            a1 = azimut_depuis_pixel(min(us), fx, cx)
            a2 = azimut_depuis_pixel(max(us), fx, cx)
            distance = distance_lidar(
                dernier_scan, (min(a1, a2) - marge, max(a1, a2) + marge))

        if not distance:
            print(f"t={t:.2f}s : pas de distance, image ignoree")
            continue

        largeur_buste = fx * LARGEUR_BUSTE_M / distance
        cote = int(round(args.facteur_recadrage * largeur_buste))
        cote = max(96, min(cote, max(largeur, hauteur)))
        centre_y = int(round(v_c - args.decalage_haut * largeur_buste))
        x0 = max(0, int(u_c) - cote // 2)
        y0 = max(0, centre_y - cote // 2)
        x1 = min(largeur, x0 + cote)
        y1 = min(hauteur, y0 + cote)
        x0, y0 = max(0, x1 - cote), max(0, y1 - cote)

        vignette = image[y0:y1, x0:x1].copy()
        h_v, l_v = vignette.shape[:2]
        echelle = args.taille_traitement / max(h_v, l_v)
        if echelle > 1.0:
            vignette = cv2.resize(vignette, None, fx=echelle, fy=echelle,
                                  interpolation=cv2.INTER_CUBIC)

        lab = cv2.cvtColor(vignette, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        vignette_traitee = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        res_mains = mains.process(
            cv2.cvtColor(vignette_traitee, cv2.COLOR_BGR2RGB))
        if not res_mains.multi_hand_landmarks:
            print(f"t={t:.2f}s : aucune main detectee, image ignoree")
            continue

        meilleure = max(res_mains.multi_hand_landmarks,
                        key=lambda m: math.hypot(
                            max(r.x for r in m.landmark)
                            - min(r.x for r in m.landmark),
                            max(r.y for r in m.landmark)
                            - min(r.y for r in m.landmark)))
        geste, n_doigts, vert = classifier(meilleure.landmark)

        restants.remove(proches[0])

        # -- production de la figure ---------------------------------------
        if args.mode == "recadrage":
            gauche = image.copy()
            cv2.rectangle(gauche, (x0, y0), (x1, y1), (200, 120, 120), 2)

            droite = vignette.copy()
            dessiner_main(droite, meilleure.landmark,
                          droite.shape[1], droite.shape[0])

            # Mise a la meme hauteur pour l'assemblage horizontal.
            h_cible = max(gauche.shape[0], droite.shape[0])
            def caler(img):
                pad = h_cible - img.shape[0]
                if pad <= 0:
                    return img
                haut = pad // 2
                return cv2.copyMakeBorder(img, haut, pad - haut, 0, 0,
                                          cv2.BORDER_CONSTANT,
                                          value=(255, 255, 255))
            gauche, droite = caler(gauche), caler(droite)
            separateur = np.full((h_cible, 40, 3), 255, dtype=np.uint8)
            figure = np.hstack([gauche, separateur, droite])

            nom = f"fig_recadrage_t{t:.2f}.png"
        else:
            figure = image.copy()
            # Squelette reporte de la vignette vers l'image complete.
            points = []
            for r in meilleure.landmark:
                u = int(round(x0 + r.x * vignette.shape[1] / echelle))
                v = int(round(y0 + r.y * vignette.shape[0] / echelle))
                points.append((u, v))
            for a, b in mp.solutions.hands.HAND_CONNECTIONS:
                cv2.line(figure, points[a], points[b], (200, 200, 60), 2)
            for pt in points:
                cv2.circle(figure, pt, 3, (60, 220, 255), -1)

            libelle = {STOP: "STOP", SUIVRE: "SUIVRE"}.get(geste, "aucun geste")
            couleur = {STOP: (0, 120, 255), SUIVRE: (0, 255, 120)}.get(
                geste, (170, 170, 170))
            bandeau = figure.copy()
            cv2.rectangle(bandeau, (0, 0), (figure.shape[1], 34), (0, 0, 0), -1)
            cv2.addWeighted(bandeau, 0.55, figure, 0.45, 0, figure)
            cv2.putText(figure, libelle, (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)

            nom = f"fig_geste_{libelle.lower()}_t{t:.2f}.png"

        if args.zoom_sortie > 1:
            figure = cv2.resize(figure, None,
                                fx=args.zoom_sortie, fy=args.zoom_sortie,
                                interpolation=cv2.INTER_CUBIC)

        chemin = os.path.join(args.sortie, nom)
        cv2.imwrite(chemin, figure)
        print(f"ecrit {chemin}   (distance {distance:.2f} m, "
              f"geste {geste or 'aucun'}, {n_doigts} doigts tendus)")
        produits += 1

    pose.close()
    mains.close()

    if restants:
        print(f"\nInstants non trouves ou inexploitables : {restants}")
        print("Augmenter --tolerance, ou choisir d'autres instants apres "
              "visionnage de la video d'apercu.")
    print(f"\n{produits} image(s) produite(s) dans {args.sortie}")


if __name__ == "__main__":
    main()