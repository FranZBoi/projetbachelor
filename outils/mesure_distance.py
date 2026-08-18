#!/usr/bin/env python3
"""
Erreur des estimateurs de distance contre une reference au metre ruban.

Croise le CSV produit par analyse_bag.py avec les intervalles de temps
correspondant a chaque position connue, et calcule pour chaque estimateur
(LiDAR et camera de profondeur) le biais, la dispersion et l'erreur
absolue.

C'est la seule mesure du projet qui dise lequel des deux capteurs est le
plus JUSTE. Toutes les autres comparaisons opposent les deux estimateurs
entre eux, sans reference exterieure : elles quantifient leur divergence,
pas leur exactitude.

Convention : les distances de reference sont mesurees depuis l'avant du
robot, tandis que les estimateurs renvoient une distance depuis le centre
optique de la camera. Le decalage est parametrable (--offset).

Usage :
    python3 mesure_distance.py /resultats/02_verite_terrain/mesures.csv \\
        --palier 10 15 1.0 --palier 20 25 2.0 --palier 30 35 3.0
"""

import argparse
import csv
import math
import statistics
import sys


def lire_csv(chemin):
    lignes = []
    with open(chemin, newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["t_s"])
            except (ValueError, KeyError):
                continue

            def flottant(cle):
                try:
                    v = float(r[cle])
                    return v if v > 0 else None
                except (ValueError, KeyError):
                    return None

            lignes.append({
                "t": t,
                "lidar": flottant("d_lidar_m"),
                "prof": flottant("d_profondeur_m"),
                "detecte": r.get("detecte") == "1",
            })
    return lignes


def statistiques_palier(valeurs, reference):
    """Renvoie un dict de statistiques, ou None si aucune mesure."""
    if not valeurs:
        return None
    erreurs = [v - reference for v in valeurs]
    return {
        "n": len(valeurs),
        "moyenne": statistics.mean(valeurs),
        "mediane": statistics.median(valeurs),
        "ecart_type": statistics.pstdev(valeurs) if len(valeurs) > 1 else 0.0,
        "biais": statistics.median(erreurs),
        "err_abs": statistics.median([abs(e) for e in erreurs]),
        "err_max": max(abs(e) for e in erreurs),
    }


def afficher_tableau(titre, resultats, unite_ref="m"):
    print(f"\n{titre}")
    print("-" * 78)
    print(f"{'reference':>10} {'n':>5} {'mediane':>10} {'biais':>9} "
          f"{'|err| med':>10} {'|err| max':>10} {'ecart-type':>11}")
    print("-" * 78)
    for reference, stats in resultats:
        if stats is None:
            print(f"{reference:>9.2f}{unite_ref} {'--':>5} "
                  f"{'aucune mesure exploitable':>50}")
            continue
        print(f"{reference:>9.2f}{unite_ref} {stats['n']:>5} "
              f"{stats['mediane']:>9.3f}m {stats['biais']:>+8.3f}m "
              f"{stats['err_abs']:>9.3f}m {stats['err_max']:>9.3f}m "
              f"{stats['ecart_type']:>10.3f}m")


def synthese(resultats, nom):
    """Agrege les paliers pour une conclusion globale."""
    valides = [s for _, s in resultats if s is not None]
    if not valides:
        print(f"\n{nom} : aucune mesure exploitable.")
        return None

    biais = [s["biais"] for s in valides]
    err = [s["err_abs"] for s in valides]
    total = sum(s["n"] for s in valides)

    # Un biais de meme signe sur tous les paliers traduit un decalage
    # systematique, corrigeable par une constante. Un biais qui change de
    # signe ou croit avec la distance traduit autre chose.
    signes = {b > 0 for b in biais}
    constant = len(signes) == 1

    print(f"\n{nom}")
    print(f"  mesures retenues     : {total}")
    print(f"  biais median moyen   : {statistics.mean(biais):+.3f} m")
    print(f"  erreur absolue moy.  : {statistics.mean(err):.3f} m")
    print(f"  biais {'de signe constant' if constant else 'de signe variable'} "
          f"sur les paliers")
    if constant:
        print(f"    -> decalage systematique, corrigeable par une constante")
    else:
        print(f"    -> pas de decalage simple : dispersion ou effet dependant "
              f"de la distance")
    return {"total": total,
            "biais": statistics.mean(biais),
            "err": statistics.mean(err),
            "constant": constant}


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("csv", help="CSV produit par analyse_bag.py")
    parseur.add_argument("--palier", nargs=3, action="append",
                         metavar=("T_DEBUT", "T_FIN", "DISTANCE"),
                         required=True,
                         help="intervalle de temps (s) et distance reelle (m)")
    parseur.add_argument("--offset", type=float, default=0.0,
                         help="a ajouter aux distances de reference si elles "
                              "sont mesurees depuis un autre point que le "
                              "centre optique (m)")
    parseur.add_argument("--marge", type=float, default=1.0,
                         help="secondes retranchees de chaque bord d'intervalle, "
                              "pour ecarter les phases de deplacement (defaut 1)")
    args = parseur.parse_args()

    lignes = lire_csv(args.csv)
    if not lignes:
        sys.exit(f"Aucune donnee exploitable dans {args.csv}")

    paliers = []
    for t0, t1, d in args.palier:
        paliers.append((float(t0) + args.marge,
                        float(t1) - args.marge,
                        float(d) + args.offset))
    paliers.sort(key=lambda p: p[2])

    print("=" * 78)
    print("ERREUR DES ESTIMATEURS DE DISTANCE")
    print("=" * 78)
    print(f"Source        : {args.csv}")
    print(f"Duree du CSV  : {lignes[-1]['t']:.1f} s, {len(lignes)} images")
    print(f"Marge de bord : {args.marge:.1f} s retranchee de chaque intervalle")
    if args.offset:
        print(f"Offset        : {args.offset:+.3f} m applique aux references")

    res_lidar = []
    res_prof = []
    detail = []

    for t0, t1, reference in paliers:
        fenetre = [l for l in lignes if t0 <= l["t"] <= t1]
        v_lidar = [l["lidar"] for l in fenetre if l["lidar"] is not None]
        v_prof = [l["prof"] for l in fenetre if l["prof"] is not None]
        n_det = sum(1 for l in fenetre if l["detecte"])

        res_lidar.append((reference, statistiques_palier(v_lidar, reference)))
        res_prof.append((reference, statistiques_palier(v_prof, reference)))
        detail.append((reference, len(fenetre), n_det, len(v_lidar), len(v_prof)))

    print("\nCouverture par palier")
    print("-" * 78)
    print(f"{'reference':>10} {'images':>8} {'detectee':>10} "
          f"{'mes. LiDAR':>12} {'mes. prof.':>12}")
    print("-" * 78)
    for reference, n_img, n_det, n_lid, n_prof in detail:
        taux = 100.0 * n_det / n_img if n_img else 0.0
        print(f"{reference:>9.2f}m {n_img:>8} {n_det:>6} ({taux:>3.0f}%) "
              f"{n_lid:>12} {n_prof:>12}")

    afficher_tableau("LiDAR (RPLIDAR A3, groupe le plus proche du secteur)",
                     res_lidar)
    afficher_tableau("Camera de profondeur (Orbbec Astra, mediane 11x11 px)",
                     res_prof)

    print("\n" + "=" * 78)
    print("SYNTHESE")
    print("=" * 78)
    s_lidar = synthese(res_lidar, "LiDAR")
    s_prof = synthese(res_prof, "Camera de profondeur")

    if s_lidar and s_prof:
        print("\nComparaison")
        meilleur = ("LiDAR" if s_lidar["err"] < s_prof["err"]
                    else "camera de profondeur")
        print(f"  Estimateur le plus juste : {meilleur}")
        print(f"    LiDAR      {s_lidar['err']:.3f} m d'erreur absolue moyenne")
        print(f"    Profondeur {s_prof['err']:.3f} m")
        print("\n  Rappel : la personne etant IMMOBILE, une jambe reste en "
              "avant\n  de facon permanente. Le biais du LiDAR ne s'annule "
              "donc pas comme\n  il le fait en marche, ou les deux chevilles "
              "alternent autour du\n  bassin sur un cycle de foulee.")


if __name__ == "__main__":
    main()
