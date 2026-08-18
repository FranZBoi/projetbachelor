#!/usr/bin/env python3
"""
Inspection de la geometrie capteurs et analyse du biais profondeur/LiDAR.

Deux volets :

1. Lecture de /tf_static dans le bag : affiche les transformations declarees
   par l'URDF du robot, en particulier entre le repere du LiDAR et celui de
   la camera. Donne la rotation ET la translation reelles, la seconde etant
   absente de la calibration par balayage angulaire.

2. Analyse du CSV produit par analyse_bag.py : erreur signee (LiDAR moins
   profondeur) plutot qu'absolue, et evolution de cette erreur en fonction
   de la distance. Un biais constant traduit un decalage geometrique ;
   un biais croissant avec la distance traduit un probleme d'echelle ou de
   translation ; un bruit centre sur zero traduit une erreur d'appariement.

Usage :
    python3 inspecter_geometrie.py /bags/01_deplacement_test
    python3 inspecter_geometrie.py /bags/01_deplacement_test \
        --csv /bags/01_deplacement_test_analyse/mesures.csv
"""

import argparse
import csv
import math
import os
import statistics
import sys

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_bag import ouvrir_bag  # noqa: E402

TOPIC_TF_STATIC = "/tf_static"


# ----------------------------------------------------------------------------
# VOLET 1 : GEOMETRIE
# ----------------------------------------------------------------------------


def quaternion_vers_euler(x, y, z, w):
    """Convertit un quaternion en (roulis, tangage, lacet) en radians."""
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roulis = math.atan2(sinr, cosr)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    tangage = math.asin(sinp)

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    lacet = math.atan2(siny, cosy)

    return roulis, tangage, lacet


def lire_tf_static(chemin_bag):
    """Extrait toutes les transformations statiques du bag."""
    lecteur, types = ouvrir_bag(chemin_bag)
    if TOPIC_TF_STATIC not in types:
        return None

    classe = get_message(types[TOPIC_TF_STATIC])
    transformations = {}

    while lecteur.has_next():
        topic, donnees, _ = lecteur.read_next()
        if topic != TOPIC_TF_STATIC:
            continue
        msg = deserialize_message(donnees, classe)
        for tr in msg.transforms:
            cle = (tr.header.frame_id, tr.child_frame_id)
            transformations[cle] = tr

    return transformations


def afficher_geometrie(transformations):
    print("=" * 74)
    print("VOLET 1 — TRANSFORMATIONS STATIQUES DECLAREES (URDF)")
    print("=" * 74)

    if not transformations:
        print("Aucune transformation statique trouvee dans le bag.")
        return

    print(f"{'parent':<24} {'enfant':<26} "
          f"{'x':>7} {'y':>7} {'z':>7} {'lacet':>9}")
    print("-" * 74)

    for (parent, enfant), tr in sorted(transformations.items()):
        t = tr.transform.translation
        r = tr.transform.rotation
        _, _, lacet = quaternion_vers_euler(r.x, r.y, r.z, r.w)
        print(f"{parent:<24} {enfant:<26} "
              f"{t.x:>7.3f} {t.y:>7.3f} {t.z:>7.3f} "
              f"{math.degrees(lacet):>8.1f}°")

    # Reperes interessants pour la fusion camera / LiDAR
    interessants = [c for c in transformations
                    if any(m in c[1].lower() for m in
                           ("laser", "lidar", "scan", "camera", "astra", "depth", "color"))]
    if interessants:
        print("\nReperes pertinents pour la fusion :")
        for cle in sorted(interessants):
            tr = transformations[cle]
            t = tr.transform.translation
            r = tr.transform.rotation
            _, _, lacet = quaternion_vers_euler(r.x, r.y, r.z, r.w)
            print(f"  {cle[0]} -> {cle[1]}")
            print(f"      translation  x={t.x:+.3f} m  y={t.y:+.3f} m  z={t.z:+.3f} m")
            print(f"      lacet        {math.degrees(lacet):+.2f}°")

    print("\nLecture : un decalage en x entre le LiDAR et la camera introduit une")
    print("erreur de distance qui NE dependrait pas de l'angle mais s'ajouterait")
    print("directement aux mesures. Un decalage en y decale l'azimut d'autant plus")
    print("que la cible est proche. La calibration par balayage n'a corrige que la")
    print("rotation : comparer le lacet ci-dessus aux -175 degres mesures.")


# ----------------------------------------------------------------------------
# VOLET 2 : BIAIS
# ----------------------------------------------------------------------------


def analyser_csv(chemin_csv):
    print("\n" + "=" * 74)
    print("VOLET 2 — ERREUR SIGNEE (LiDAR moins profondeur)")
    print("=" * 74)

    if not os.path.isfile(chemin_csv):
        print(f"CSV introuvable : {chemin_csv}")
        return

    couples = []
    with open(chemin_csv, newline="") as f:
        for ligne in csv.DictReader(f):
            try:
                dp = float(ligne["d_profondeur_m"])
                dl = float(ligne["d_lidar_m"])
            except (ValueError, KeyError):
                continue
            couples.append((dp, dl))

    if len(couples) < 10:
        print("Trop peu de couples de mesures valides.")
        return

    erreurs = [dl - dp for dp, dl in couples]

    print(f"Couples exploitables      : {len(couples)}")
    print(f"Erreur signee moyenne     : {statistics.mean(erreurs):+.3f} m")
    print(f"Erreur signee mediane     : {statistics.median(erreurs):+.3f} m")
    print(f"Ecart-type                : {statistics.pstdev(erreurs):.3f} m")

    positives = sum(1 for e in erreurs if e > 0)
    print(f"LiDAR plus loin que la profondeur : "
          f"{100.0 * positives / len(erreurs):.1f} % des cas")

    print("\nErreur par tranche de distance (reference = profondeur) :")
    print(f"{'tranche':<14} {'n':>6} {'err. mediane':>14} {'err. absolue med.':>19}")
    print("-" * 58)
    bornes = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5),
              (2.5, 3.0), (3.0, 4.0), (4.0, 8.0)]
    for bas, haut in bornes:
        tranche = [dl - dp for dp, dl in couples if bas <= dp < haut]
        if len(tranche) < 5:
            continue
        med = statistics.median(tranche)
        med_abs = statistics.median([abs(e) for e in tranche])
        print(f"{bas:.1f}-{haut:.1f} m{'':<5} {len(tranche):>6} "
              f"{med:>+13.3f} m {med_abs:>18.3f} m")

    print("\nInterpretation :")
    print("  - erreur mediane a peu pres constante d'une tranche a l'autre")
    print("    -> biais geometrique fixe, corrigeable par une constante")
    print("  - erreur qui croit avec la distance")
    print("    -> probleme d'echelle, ou secteur angulaire trop large qui")
    print("       capte l'arriere-plan (le secteur couvre d'autant plus de")
    print("       largeur reelle que la cible est loin)")
    print("  - erreur centree sur zero mais tres dispersee")
    print("    -> pas de biais : mauvais appariement image/scan ou cible mal isolee")


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag", help="repertoire du rosbag")
    parseur.add_argument("--csv", default=None,
                         help="CSV produit par analyse_bag.py "
                              "(defaut : <bag>_analyse/mesures.csv)")
    args = parseur.parse_args()

    transformations = lire_tf_static(args.bag)
    if transformations is None:
        print("Le bag ne contient pas /tf_static.")
    else:
        afficher_geometrie(transformations)

    csv_defaut = os.path.join(args.bag.rstrip("/") + "_analyse", "mesures.csv")
    analyser_csv(args.csv or csv_defaut)


if __name__ == "__main__":
    main()
