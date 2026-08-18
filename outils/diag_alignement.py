#!/usr/bin/env python3
"""
Diagnostic visuel de l'alignement entre l'image couleur et la carte de
profondeur.

Pour chaque instant demande, produit une image cote a cote :
  - a gauche  : l'image couleur avec le point d'ancrage MediaPipe
  - a droite  : la carte de profondeur colorisee, avec le MEME point,
                obtenu par simple mise a l'echelle des coordonnees

Si la croix tombe sur la personne a gauche mais dans le vide a droite,
la correspondance pixel couleur -> pixel profondeur est fausse : soit la
registration materielle ne s'applique pas, soit la mise a l'echelle naive
ne suffit pas (les deux capteurs de l'Astra n'ont pas le meme champ).

Usage :
    python3 diag_alignement.py /bags/01_deplacement_test 5.99 16.49 35.78
    python3 diag_alignement.py /bags/01_deplacement_test 5.99 --sortie /bags/diag
"""

import argparse
import os
import sys

import cv2
import numpy as np

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_bag import (  # noqa: E402
    PROFONDEUR_FENETRE,
    TOPIC_COULEUR,
    TOPIC_PROFONDEUR,
    decoder_couleur,
    decoder_profondeur,
    mp_pose,
    ouvrir_bag,
    point_ancrage,
)

PROFONDEUR_MAX_AFFICHEE = 4.0  # metres, pour l'echelle de couleurs


def coloriser(carte, largeur, hauteur):
    """Carte de profondeur uint16 (mm) -> image BGR lisible."""
    vis = np.clip(carte.astype(np.float32) / (PROFONDEUR_MAX_AFFICHEE * 1000.0),
                  0.0, 1.0)
    vis = (vis * 255).astype(np.uint8)
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    vis[carte == 0] = (0, 0, 0)  # pas de mesure -> noir
    return cv2.resize(vis, (largeur, hauteur), interpolation=cv2.INTER_NEAREST)


def valeur_profondeur(carte, u, v, largeur, hauteur):
    """Mediane sur une petite fenetre, en metres, ou None."""
    hp, lp = carte.shape
    ud = int(round(u * lp / largeur))
    vd = int(round(v * hp / hauteur))
    u0, u1 = max(0, ud - PROFONDEUR_FENETRE), min(lp, ud + PROFONDEUR_FENETRE + 1)
    v0, v1 = max(0, vd - PROFONDEUR_FENETRE), min(hp, vd + PROFONDEUR_FENETRE + 1)
    if u0 >= u1 or v0 >= v1:
        return None, (ud, vd)
    fen = carte[v0:v1, u0:u1].astype(np.float32)
    valides = fen[fen > 0]
    if valides.size == 0:
        return None, (ud, vd)
    return float(np.median(valides)) / 1000.0, (ud, vd)


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag", help="repertoire du rosbag")
    parseur.add_argument("instants", nargs="+", type=float,
                         help="instants a extraire, en secondes")
    parseur.add_argument("--sortie", default="/bags", help="repertoire de sortie")
    parseur.add_argument("--tolerance", type=float, default=0.05,
                         help="tolerance d'appariement temporel (s)")
    args = parseur.parse_args()

    os.makedirs(args.sortie, exist_ok=True)

    lecteur, types = ouvrir_bag(args.bag)
    if TOPIC_PROFONDEUR not in types:
        sys.exit("Le bag ne contient pas de carte de profondeur.")
    classes = {nom: get_message(typ) for nom, typ in types.items()}

    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1)
    carte = None
    t0 = None
    produits = 0
    restants = list(args.instants)

    while lecteur.has_next() and restants:
        topic, donnees, t_ns = lecteur.read_next()

        if topic == TOPIC_PROFONDEUR:
            carte = decoder_profondeur(deserialize_message(donnees, classes[topic]))
            continue
        if topic != TOPIC_COULEUR:
            continue

        if t0 is None:
            t0 = t_ns
        t = (t_ns - t0) / 1e9

        proche = [c for c in restants if abs(t - c) < args.tolerance]
        if not proche or carte is None:
            continue
        restants.remove(proche[0])

        image = decoder_couleur(deserialize_message(donnees, classes[topic]))
        if image is None:
            continue
        hauteur, largeur = image.shape[:2]

        resultats = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if resultats.pose_landmarks is None:
            print(f"t={t:.2f}s : aucune detection, image ignoree")
            continue
        ancre = point_ancrage(resultats.pose_landmarks.landmark, largeur, hauteur)
        if ancre is None:
            continue
        u, v, origine = ancre

        distance, (ud, vd) = valeur_profondeur(carte, u, v, largeur, hauteur)
        vis = coloriser(carte, largeur, hauteur)

        gauche = image.copy()
        cv2.drawMarker(gauche, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.drawMarker(vis, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)

        duo = np.hstack([gauche, vis])

        bandeau = duo.copy()
        cv2.rectangle(bandeau, (0, 0), (duo.shape[1], 24), (0, 0, 0), -1)
        cv2.addWeighted(bandeau, 0.6, duo, 0.4, 0, duo)

        txt_d = f"{distance:.2f} m" if distance is not None else "aucune mesure"
        legende = (f"t={t:.2f}s  ancre={origine}  "
                   f"px couleur=({u},{v})  px profondeur=({ud},{vd})  "
                   f"profondeur lue={txt_d}")
        cv2.putText(duo, legende, (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(duo, "COULEUR", (6, hauteur - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(duo, "PROFONDEUR (bleu=proche, rouge=loin, noir=aucune)",
                    (largeur + 6, hauteur - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        chemin = os.path.join(args.sortie, f"diag_{t:.2f}.png")
        cv2.imwrite(chemin, duo)
        print(f"ecrit {chemin}   (profondeur lue : {txt_d})")
        produits += 1

    pose.close()

    if restants:
        print(f"\nInstants non trouves : {restants}")
        print("Augmenter --tolerance ou verifier que ces instants existent "
              "dans le bag.")
    print(f"\n{produits} image(s) produite(s) dans {args.sortie}")
    print("\nLecture : si la croix tombe sur la personne a gauche mais dans le")
    print("vide (ou sur un mur) a droite, la correspondance couleur/profondeur")
    print("est fausse et toute la comparaison de distance est a revoir.")


if __name__ == "__main__":
    main()
