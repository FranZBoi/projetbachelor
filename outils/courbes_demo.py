#!/usr/bin/env python3
"""
Courbes temporelles d'une session de suivi.  (version 2)

Combine deux sources complementaires :

  - le BAG, pour les topics de decision (/cmd_vel, /suivi/etat, /geste) et
    l'odometrie (/odometry/filtered) ;
  - un CSV optionnel produit par analyse_bag_yolo.py sur le meme bag, pour la
    distance a la cible.

Cette separation vient d'une contrainte pratique : /cible transporte un type
de message personnalise (suivi_msgs/Cible), que le conteneur d'enregistrement
generique ne sait pas deserialiser et n'a donc pas capture. La distance est
recuperee en rejouant la perception hors ligne, ce qui donne exactement la
meme information.

L'odometrie apporte un element que /cible ne donnerait pas : la vitesse
REELLEMENT atteinte par les roues, a comparer a la vitesse commandee. L'ecart
entre les deux mesure la reponse dynamique de la plateforme, rampe
d'acceleration incluse.

Sorties :
  - <sortie>/courbes.png  : figure a quatre panneaux
  - <sortie>/serie.csv    : series temporelles alignees
  - un resume chiffre des phases, de la regulation et des commandes

Usage :
    python3 courbes_demo.py /bags/07_demo_suivi
    python3 courbes_demo.py /bags/07_demo_suivi \\
        --csv-distance /resultats/07_yolo/mesures.csv
"""

import argparse
import csv
import os
import statistics
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")   # aucun affichage interactif dans un conteneur
import matplotlib.pyplot as plt

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

TOPIC_CMD = "/cmd_vel"
TOPIC_ETAT = "/suivi/etat"
TOPIC_GESTE = "/geste"
TOPIC_ODOM = "/odometry/filtered"
TOPIC_CIBLE = "/cible"          # present seulement si le type etait connu

COULEURS_ETAT = {
    "SUIVI": "#2ca02c",
    "ATTENTE": "#5a8fd6",
    "RECHERCHE": "#ff9f1c",
    "PAUSE": "#c837ab",
    "ARRET": "#d62728",
}
ORDRE_ETATS = ["ARRET", "RECHERCHE", "ATTENTE", "PAUSE", "SUIVI"]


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


def lire_bag(chemin):
    """Extrait les series du bag. Renvoie un dict de listes."""
    lecteur, types = ouvrir_bag(chemin)

    if TOPIC_CMD not in types:
        print(f"Topic {TOPIC_CMD} absent : ce bag n'a pas ete enregistre "
              "pendant une session de suivi.")
        print("Topics presents :")
        for t in sorted(types):
            print(f"  {t}")
        sys.exit(1)

    interessants = [t for t in (TOPIC_CMD, TOPIC_ETAT, TOPIC_GESTE,
                                TOPIC_ODOM, TOPIC_CIBLE) if t in types]
    classes = {nom: get_message(types[nom]) for nom in interessants}

    donnees = {"cmd": [], "etat": [], "geste": [], "odom": [], "cible": []}
    t0 = None

    while lecteur.has_next():
        topic, brut, t_ns = lecteur.read_next()
        if topic not in interessants:
            continue
        if t0 is None:
            t0 = t_ns
        t = (t_ns - t0) / 1e9
        msg = deserialize_message(brut, classes[topic])

        if topic == TOPIC_CMD:
            donnees["cmd"].append({"t": t,
                                   "v": float(msg.linear.x),
                                   "w": float(msg.angular.z)})
        elif topic == TOPIC_ETAT:
            donnees["etat"].append({"t": t, "etat": msg.data})
        elif topic == TOPIC_GESTE:
            donnees["geste"].append({"t": t, "geste": msg.data})
        elif topic == TOPIC_ODOM:
            donnees["odom"].append({"t": t,
                                    "v": float(msg.twist.twist.linear.x),
                                    "w": float(msg.twist.twist.angular.z)})
        elif topic == TOPIC_CIBLE:
            donnees["cible"].append({
                "t": t,
                "valide": bool(msg.valide),
                "distance": float(msg.distance) if msg.distance > 0 else None,
            })

    donnees["t_fin"] = max([c["t"] for c in donnees["cmd"]] or [0.0])
    return donnees, types


def lire_csv_distance(chemin):
    """Lit un CSV produit par analyse_bag_yolo.py ou analyse_bag.py.

    Les deux exposent une colonne t_s et une colonne d_lidar_m ; le premier
    ajoute id_cible, ce qui permet de reperer les changements de cible.
    """
    lignes = []
    with open(chemin, newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["t_s"])
            except (ValueError, KeyError):
                continue
            try:
                d = float(r["d_lidar_m"])
                d = d if d > 0 else None
            except (ValueError, KeyError):
                d = None
            lignes.append({"t": t, "d": d,
                           "id": r.get("id_cible", "").strip()})
    return lignes


# ----------------------------------------------------------------------------
# TRACE
# ----------------------------------------------------------------------------


def segments_etats(etats, t_fin):
    """Regroupe les etats consecutifs identiques en segments."""
    if not etats:
        return []
    segments = []
    courant = etats[0]["etat"]
    debut = etats[0]["t"]
    for e in etats[1:]:
        if e["etat"] != courant:
            segments.append((debut, e["t"], courant))
            courant = e["etat"]
            debut = e["t"]
    segments.append((debut, t_fin, courant))
    return segments


def tracer(donnees, distances, chemin, consigne, zone_morte, titre):
    t_fin = donnees["t_fin"]
    segs = segments_etats(donnees["etat"], t_fin)

    # Le panneau odometrie n'est trace que si les donnees existent.
    a_odom = bool(donnees["odom"])
    n_panneaux = 4 if a_odom else 3
    ratios = [3, 3, 2, 1] if a_odom else [3, 3, 1]

    fig, axes = plt.subplots(n_panneaux, 1, figsize=(11, 3 + 2.2 * n_panneaux),
                             sharex=True, gridspec_kw={"height_ratios": ratios})
    fig.suptitle(titre, fontsize=13)
    i = 0

    # -- distance ---------------------------------------------------------
    ax = axes[i]
    i += 1
    ax.axhspan(consigne - zone_morte, consigne + zone_morte,
               color="#2ca02c", alpha=0.12,
               label=f"zone morte ({consigne:.2f} ± {zone_morte:.2f} m)")
    ax.axhline(consigne, color="#2ca02c", ls="--", lw=1)

    if distances:
        t_d = [l["t"] for l in distances if l["d"]]
        d = [l["d"] for l in distances if l["d"]]
        ax.plot(t_d, d, lw=1.2, color="#1f4e8c",
                label="distance à la cible (LiDAR)")
        t_perdu = [l["t"] for l in distances if not l["d"]]
        if t_perdu:
            ax.plot(t_perdu, [0.05] * len(t_perdu), "|", color="#d62728",
                    ms=6, alpha=0.4, label="pas de cible")
    elif donnees["cible"]:
        t_d = [c["t"] for c in donnees["cible"] if c["distance"]]
        d = [c["distance"] for c in donnees["cible"] if c["distance"]]
        ax.plot(t_d, d, lw=1.2, color="#1f4e8c", label="distance (/cible)")
    else:
        ax.text(0.5, 0.5, "aucune source de distance\n"
                          "(fournir --csv-distance)",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=9, color="#888888")

    ax.set_ylabel("distance (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    # -- commandes ---------------------------------------------------------
    ax = axes[i]
    i += 1
    t_c = [c["t"] for c in donnees["cmd"]]
    ax.plot(t_c, [c["v"] for c in donnees["cmd"]], lw=1.3, color="#1f4e8c",
            label="v commandée (m/s)")
    ax.plot(t_c, [c["w"] for c in donnees["cmd"]], lw=1.0, color="#ff7f0e",
            label="ω commandée (rad/s)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("commande")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    # -- odometrie ---------------------------------------------------------
    if a_odom:
        ax = axes[i]
        i += 1
        t_o = [o["t"] for o in donnees["odom"]]
        ax.plot(t_c, [c["v"] for c in donnees["cmd"]], lw=0.9,
                color="#1f4e8c", alpha=0.45, label="v commandée")
        ax.plot(t_o, [o["v"] for o in donnees["odom"]], lw=1.3,
                color="#2ca02c", label="v mesurée (odométrie)")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("vitesse (m/s)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)

    # -- etats -------------------------------------------------------------
    ax = axes[i]
    presents = [e for e in ORDRE_ETATS if any(s[2] == e for s in segs)]
    for t0, t1, etat in segs:
        if etat not in presents:
            continue
        ax.barh(presents.index(etat), t1 - t0, left=t0, height=0.7,
                color=COULEURS_ETAT.get(etat, "#888888"))
    ax.set_yticks(range(len(presents)))
    ax.set_yticklabels(presents, fontsize=8)
    ax.set_xlabel("temps (s)")
    ax.grid(axis="x", alpha=0.25)

    # -- gestes, reportes sur tous les panneaux ---------------------------
    for g in donnees["geste"]:
        for a in axes:
            a.axvline(g["t"], color="#c837ab", ls=":", lw=1.3, alpha=0.85)
        axes[0].annotate(g["geste"], (g["t"], axes[0].get_ylim()[1]),
                         textcoords="offset points", xytext=(3, -14),
                         fontsize=7.5, color="#c837ab", rotation=90)

    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag")
    parseur.add_argument("--sortie", default=None)
    parseur.add_argument("--csv-distance", default=None,
                         help="CSV produit par analyse_bag_yolo.py sur le "
                              "meme bag, pour la courbe de distance")
    parseur.add_argument("--consigne", type=float, default=0.70)
    parseur.add_argument("--zone-morte", type=float, default=0.25)
    parseur.add_argument("--titre", default=None)
    args = parseur.parse_args()

    if not os.path.isdir(args.bag):
        sys.exit(f"Repertoire introuvable : {args.bag}")
    sortie = args.sortie or (args.bag.rstrip("/") + "_courbes")
    os.makedirs(sortie, exist_ok=True)

    donnees, types = lire_bag(args.bag)

    distances = []
    if args.csv_distance:
        if not os.path.isfile(args.csv_distance):
            sys.exit(f"CSV introuvable : {args.csv_distance}")
        distances = lire_csv_distance(args.csv_distance)
    else:
        defaut = os.path.join(os.path.dirname(sortie.rstrip("/")),
                              "07_yolo", "mesures.csv")
        if os.path.isfile(defaut):
            print(f"CSV de distance trouve automatiquement : {defaut}")
            distances = lire_csv_distance(defaut)

    nom = os.path.basename(args.bag.rstrip("/"))
    titre = args.titre or f"Session de suivi — {nom}"
    chemin_png = os.path.join(sortie, "courbes.png")
    tracer(donnees, distances, chemin_png, args.consigne, args.zone_morte,
           titre)

    # -- serie exportee -----------------------------------------------------
    chemin_csv = os.path.join(sortie, "serie.csv")
    with open(chemin_csv, "w", newline="") as f:
        plume = csv.writer(f)
        plume.writerow(["t_s", "v_commandee", "w_commandee"])
        for c in donnees["cmd"]:
            plume.writerow([f"{c['t']:.3f}", f"{c['v']:.4f}", f"{c['w']:.4f}"])

    # -- resume -------------------------------------------------------------
    t_fin = donnees["t_fin"]
    segs = segments_etats(donnees["etat"], t_fin)
    duree_par_etat = {}
    for t0, t1, etat in segs:
        duree_par_etat[etat] = duree_par_etat.get(etat, 0.0) + (t1 - t0)

    print("=" * 70)
    print(f"SESSION DE SUIVI — {nom}")
    print("=" * 70)
    print(f"Duree              : {t_fin:.1f} s")
    print(f"Messages /cmd_vel  : {len(donnees['cmd'])}")
    print(f"Sources : bag ({', '.join(t for t in (TOPIC_CMD, TOPIC_ETAT, TOPIC_GESTE, TOPIC_ODOM) if t in types)})")
    if distances:
        print(f"          CSV de distance ({len(distances)} images)")

    if duree_par_etat:
        print("\nTemps passe par etat")
        print("-" * 70)
        for etat in ORDRE_ETATS:
            if etat in duree_par_etat:
                d = duree_par_etat[etat]
                print(f"  {etat:<10} {d:>6.1f} s  ({100.0 * d / t_fin:>4.1f} %)")
        print(f"  transitions : {len(segs) - 1}")

    d_val = [l["d"] for l in distances if l["d"]]
    if d_val:
        dans_zone = sum(1 for d in d_val
                        if abs(d - args.consigne) <= args.zone_morte)
        print("\nRegulation de distance")
        print("-" * 70)
        print(f"  mediane            : {statistics.median(d_val):.2f} m "
              f"(consigne {args.consigne:.2f} m)")
        print(f"  min / max          : {min(d_val):.2f} m / {max(d_val):.2f} m")
        print(f"  dans la zone morte : {dans_zone} "
              f"({100.0 * dans_zone / len(d_val):.1f} %)")

    if donnees["cmd"]:
        v = [c["v"] for c in donnees["cmd"]]
        w = [abs(c["w"]) for c in donnees["cmd"]]
        bouge = [x for x in v if abs(x) > 0.01]
        print("\nCommandes")
        print("-" * 70)
        print(f"  v max              : {max(v):.3f} m/s")
        if bouge:
            print(f"  v mediane en mouvement : {statistics.median(bouge):.3f} m/s")
        print(f"  |w| max            : {max(w):.3f} rad/s")
        arret = sum(1 for x in v if abs(x) < 0.01)
        print(f"  a l'arret          : {arret} echantillons "
              f"({100.0 * arret / len(v):.1f} %)")

    if donnees["odom"]:
        vo = [o["v"] for o in donnees["odom"]]
        print("\nOdometrie (vitesse reellement atteinte)")
        print("-" * 70)
        print(f"  v max mesuree      : {max(vo):.3f} m/s")
        print(f"  v max commandee    : {max(c['v'] for c in donnees['cmd']):.3f} m/s")
        print("  L'ecart entre les deux reflete la rampe d'acceleration et")
        print("  la reponse de la plateforme.")

    if donnees["geste"]:
        print("\nGestes recus")
        print("-" * 70)
        for g in donnees["geste"]:
            print(f"  t={g['t']:6.2f} s   {g['geste']}")
    else:
        print("\nAucun geste recu pendant la session.")

    print(f"\nFigure : {chemin_png}")
    print(f"CSV    : {chemin_csv}")


if __name__ == "__main__":
    main()