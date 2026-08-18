#!/usr/bin/env python3
"""
Analyse hors ligne d'un rosbag avec YOLO et ByteTrack.

Pendant du script analyse_bag.py, qui traite le meme bag avec MediaPipe.
Les deux emploient le MEME module de fusion pour la distance : une
difference de resultat est donc attribuable au detecteur, pas a la chaine
d'estimation.

Sorties :
  - <sortie>/apercu.mp4     : video annotee (boites, identifiants, cible)
  - <sortie>/mesures.csv    : une ligne par image
  - <sortie>/pistes.csv     : une ligne par piste vue, avec sa duree de vie
  - un resume chiffre affiche en fin d'execution

La mesure centrale : le nombre de CHANGEMENTS D'IDENTITE de la cible
verrouillee. C'est ce que MediaPipe Pose ne peut pas mesurer, puisqu'il ne
suit qu'une personne et n'a aucune notion d'identite. ByteTrack associe les
detections d'une image a l'autre sur la position et le recouvrement des
boites, sans modele d'apparence : une occultation par un tiers peut donc
produire une reattribution d'identifiant. C'est precisement ce que DeepSORT
corrige par un descripteur appris.

Usage :
    python3 analyse_bag_yolo.py /bags/04_deux_personnes
    python3 analyse_bag_yolo.py /bags/04_deux_personnes --imgsz 640
    python3 analyse_bag_yolo.py /bags/04_deux_personnes \\
        --tracker botsort.yaml --n-abandon 45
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
from ultralytics import YOLO

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Constantes geometriques et estimateurs partages avec le detecteur temps
# reel. On les redefinit ici plutot que d'importer le paquet ROS, afin que
# le script reste utilisable sans workspace compile.
LIDAR_DECALAGE_RAD = math.radians(180)
LIDAR_AVANCE_M = 0.036
FOV_HORIZONTAL_DEG = 60.0

TOPIC_COULEUR = "/camera/color/image_raw/compressed"
TOPIC_INFO = "/camera/color/camera_info"
TOPIC_SCAN = "/scan"

CLASSE_PERSONNE = 0



# GEOMETRIE ET DISTANCE



def focale_par_defaut(largeur):
    return (largeur / 2.0) / math.tan(math.radians(FOV_HORIZONTAL_DEG / 2.0))


def azimut_depuis_pixel(u, fx, cx):
    return -math.atan2(u - cx, fx)


def secteur_depuis_bornes(u_min, u_max, fx, cx, marge_rad):
    a1 = azimut_depuis_pixel(u_min, fx, cx)
    a2 = azimut_depuis_pixel(u_max, fx, cx)
    return (min(a1, a2) - marge_rad, max(a1, a2) + marge_rad)


def distance_lidar(scan, secteur, tolerance_groupe=0.30, min_points=2):
    """Distance au groupe de faisceaux le plus proche dans le secteur vise."""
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
    masque = (np.isfinite(ech)
              & (ech > max(scan.range_min, 0.05))
              & (ech < scan.range_max))
    valides = ech[masque]
    if valides.size == 0:
        return None

    plus_proche = float(np.min(valides))
    groupe = valides[valides <= plus_proche + tolerance_groupe]
    if groupe.size < min_points:
        return None

    return float(np.median(groupe)) + LIDAR_AVANCE_M


class FiltreDistance:
    """Mediane glissante avec rejet des sauts invraisemblables."""

    def __init__(self, taille=15, seuil_saut=0.8, rejets_max=10):
        self.taille = taille
        self.seuil_saut = seuil_saut
        self.rejets_max = rejets_max
        self.tampon = []
        self.rejets = 0

    def reinitialiser(self):
        self.tampon.clear()
        self.rejets = 0

    def maj(self, valeur):
        if valeur is None:
            return (self.valeur(), False)
        if self.tampon:
            reference = float(np.median(self.tampon))
            if abs(valeur - reference) > self.seuil_saut:
                self.rejets += 1
                if self.rejets <= self.rejets_max:
                    return (reference, False)
                self.reinitialiser()
        self.tampon.append(valeur)
        if len(self.tampon) > self.taille:
            self.tampon.pop(0)
        self.rejets = 0
        return (float(np.median(self.tampon)), True)

    def valeur(self):
        return float(np.median(self.tampon)) if self.tampon else None



# SELECTION DE CIBLE



class SelecteurCible:
    """Choisit une piste a suivre parmi les personnes detectees, et s'y tient.

    Reproduit exactement la logique du noeud temps reel, afin que l'analyse
    hors ligne soit representative du comportement du robot.
    """

    def __init__(self, bande_centrale=0.6, n_confirmation=5, n_abandon=15):
        self.bande_centrale = bande_centrale
        self.n_confirmation = n_confirmation
        self.n_abandon = n_abandon
        self.id_verrouille = None
        self.id_candidat = None
        self.compteur_candidat = 0
        self.compteur_absence = 0

    def reinitialiser(self):
        self.id_verrouille = None
        self.id_candidat = None
        self.compteur_candidat = 0
        self.compteur_absence = 0

    def choisir(self, pistes, largeur):
        par_id = {p["id"]: p for p in pistes if p["id"] is not None}

        if self.id_verrouille is not None:
            if self.id_verrouille in par_id:
                self.compteur_absence = 0
                return par_id[self.id_verrouille], f"piste {self.id_verrouille}"
            self.compteur_absence += 1
            if self.compteur_absence >= self.n_abandon:
                perdu = self.id_verrouille
                self.reinitialiser()
                return None, f"piste {perdu} abandonnee"
            return None, (f"piste {self.id_verrouille} absente "
                          f"{self.compteur_absence}/{self.n_abandon}")

        if not par_id:
            self.id_candidat = None
            self.compteur_candidat = 0
            return None, "aucune personne"

        demi_bande = self.bande_centrale * largeur / 2.0
        centre = largeur / 2.0
        candidats = [p for p in par_id.values()
                     if abs((p["x1"] + p["x2"]) / 2.0 - centre) <= demi_bande]
        if not candidats:
            self.id_candidat = None
            self.compteur_candidat = 0
            return None, "personne hors bande centrale"

        meilleur = max(candidats, key=lambda p: p["aire"])
        if meilleur["id"] == self.id_candidat:
            self.compteur_candidat += 1
        else:
            self.id_candidat = meilleur["id"]
            self.compteur_candidat = 1

        if self.compteur_candidat >= self.n_confirmation:
            self.id_verrouille = self.id_candidat
            self.compteur_absence = 0
            return meilleur, f"piste {self.id_verrouille} verrouillee"

        return None, (f"acquisition {self.compteur_candidat}"
                      f"/{self.n_confirmation}")



# LECTURE DU BAG



def ouvrir_bag(chemin):
    lecteur = SequentialReader()
    lecteur.open(
        StorageOptions(uri=chemin, storage_id="sqlite3"),
        ConverterOptions(input_serialization_format="cdr",
                         output_serialization_format="cdr"),
    )
    types = {t.name: t.type for t in lecteur.get_all_topics_and_types()}
    return lecteur, types


def extraire_pistes(resultats):
    """Convertit la sortie Ultralytics en liste de dicts simples."""
    pistes = []
    if not resultats:
        return pistes
    boites = resultats[0].boxes
    if boites is None or boites.id is None:
        return pistes

    coords = boites.xyxy.cpu().numpy()
    confs = boites.conf.cpu().numpy()
    ids = boites.id.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), conf, piste_id in zip(coords, confs, ids):
        pistes.append({
            "id": int(piste_id),
            "x1": float(x1), "y1": float(y1),
            "x2": float(x2), "y2": float(y2),
            "conf": float(conf),
            "aire": float((x2 - x1) * (y2 - y1)),
        })
    return pistes



# ANNOTATION



def annoter(image, pistes, retenue, motif, distance, acceptee, ms, t_rel):
    hauteur, largeur = image.shape[:2]
    cv2.line(image, (largeur // 2, 0), (largeur // 2, hauteur), (90, 90, 90), 1)

    for p in pistes:
        est_cible = retenue is not None and p["id"] == retenue["id"]
        couleur = (0, 255, 0) if est_cible else (150, 150, 150)
        cv2.rectangle(image, (int(p["x1"]), int(p["y1"])),
                      (int(p["x2"]), int(p["y2"])), couleur,
                      2 if est_cible else 1)
        cv2.putText(image, f"#{p['id']} {p['conf']:.2f}",
                    (int(p["x1"]), max(10, int(p["y1"]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, couleur, 1)

    bandeau = image.copy()
    cv2.rectangle(bandeau, (0, 0), (largeur, 46), (0, 0, 0), -1)
    cv2.addWeighted(bandeau, 0.55, image, 0.45, 0, image)

    cv2.putText(image, f"t={t_rel:5.1f}s  n={len(pistes)}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    if retenue is not None:
        u = int(round((retenue["x1"] + retenue["x2"]) / 2.0))
        v = int(round((retenue["y1"] + retenue["y2"]) / 2.0))
        cv2.drawMarker(image, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        txt_d = f"{distance:.2f} m" if distance is not None else "--"
        marque = "" if acceptee else " (rej.)"
        cv2.putText(image, f"cible #{retenue['id']}  d={txt_d}{marque}",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 255, 0) if acceptee else (0, 165, 255), 1)
    else:
        cv2.putText(image, motif, (8, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 255), 1)

    cv2.putText(image, f"{ms:.0f} ms", (largeur - 70, hauteur - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    return image



# PROGRAMME PRINCIPAL



def main():
    parseur = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("bag")
    parseur.add_argument("--sortie", default=None)
    parseur.add_argument("--modele", default="/opt/modeles/yolov8n.pt")
    parseur.add_argument("--imgsz", type=int, default=320)
    parseur.add_argument("--conf", type=float, default=0.5)
    parseur.add_argument("--tracker", default="bytetrack.yaml")
    parseur.add_argument("--n-confirmation", type=int, default=5)
    parseur.add_argument("--n-abandon", type=int, default=15)
    parseur.add_argument("--marge-secteur-deg", type=float, default=2.0)
    parseur.add_argument("--fps", type=float, default=30.0)
    parseur.add_argument("--sans-video", action="store_true",
                         help="n'ecrit pas le MP4, plus rapide pour les "
                              "campagnes de mesure")
    args = parseur.parse_args()

    if not os.path.isdir(args.bag):
        sys.exit(f"Repertoire introuvable : {args.bag}")

    sortie = args.sortie or (args.bag.rstrip("/") + "_yolo")
    os.makedirs(sortie, exist_ok=True)

    lecteur, types = ouvrir_bag(args.bag)
    print("Topics presents :")
    for nom in sorted(types):
        print(f"  {nom}")
    if TOPIC_COULEUR not in types:
        sys.exit(f"\nTopic couleur absent : {TOPIC_COULEUR}")
    a_scan = TOPIC_SCAN in types
    if not a_scan:
        print(f"\nAvertissement : {TOPIC_SCAN} absent, distance desactivee.")

    classes = {nom: get_message(typ) for nom, typ in types.items()}

    print(f"\nChargement du modele {args.modele}...")
    modele = YOLO(args.modele)

    selecteur = SelecteurCible(n_confirmation=args.n_confirmation,
                               n_abandon=args.n_abandon)
    filtre = FiltreDistance()
    marge_secteur = math.radians(args.marge_secteur_deg)

    videographe = None
    chemin_video = os.path.join(sortie, "apercu.mp4")
    chemin_csv = os.path.join(sortie, "mesures.csv")
    chemin_pistes = os.path.join(sortie, "pistes.csv")

    fx = cx = None
    dernier_scan = None
    t0_bag = None

    n_images = 0
    n_avec_personne = 0
    n_verrouillees = 0
    durees_ms = []
    max_personnes = 0

    # Suivi des identites, coeur de la mesure.
    id_courant = None
    changements = []            # (t, ancien_id, nouvel_id)
    abandons = []               # (t, id)
    vie_pistes = {}             # id -> [premiere_vue, derniere_vue, n_images]

    fichier = open(chemin_csv, "w", newline="")
    plume = csv.writer(fichier)
    plume.writerow(["t_s", "n_personnes", "id_cible", "u", "v",
                    "azimut_deg", "d_lidar_m", "conf", "motif", "ms"])

    print("\nTraitement en cours...")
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
        tampon = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(tampon, cv2.IMREAD_COLOR)
        if image is None:
            continue

        if t0_bag is None:
            t0_bag = t_ns
        t_rel = (t_ns - t0_bag) / 1e9

        hauteur, largeur = image.shape[:2]
        if fx is None:
            fx = focale_par_defaut(largeur)
            cx = largeur / 2.0

        t_inf = time.perf_counter()
        resultats = modele.track(image, persist=True, classes=[CLASSE_PERSONNE],
                                 conf=args.conf, imgsz=args.imgsz,
                                 tracker=args.tracker, device="cpu",
                                 verbose=False)
        ms = (time.perf_counter() - t_inf) * 1000.0
        durees_ms.append(ms)

        pistes = extraire_pistes(resultats)
        n_images += 1
        max_personnes = max(max_personnes, len(pistes))
        if pistes:
            n_avec_personne += 1

        for p in pistes:
            if p["id"] not in vie_pistes:
                vie_pistes[p["id"]] = [t_rel, t_rel, 0]
            vie_pistes[p["id"]][1] = t_rel
            vie_pistes[p["id"]][2] += 1

        retenue, motif = selecteur.choisir(pistes, largeur)

        # -- suivi des changements d'identite -----------------------------
        nouvel_id = retenue["id"] if retenue is not None else None
        if nouvel_id is not None:
            if id_courant is not None and nouvel_id != id_courant:
                changements.append((t_rel, id_courant, nouvel_id))
            id_courant = nouvel_id
        elif "abandonnee" in motif:
            abandons.append((t_rel, id_courant))
            id_courant = None

        distance = None
        azimut = 0.0
        acceptee = False
        u = v = ""
        conf = ""

        if retenue is not None:
            n_verrouillees += 1
            u = int(round((retenue["x1"] + retenue["x2"]) / 2.0))
            v = int(round((retenue["y1"] + retenue["y2"]) / 2.0))
            conf = f"{retenue['conf']:.3f}"
            azimut = azimut_depuis_pixel(u, fx, cx)
            if a_scan:
                secteur = secteur_depuis_bornes(retenue["x1"], retenue["x2"],
                                                fx, cx, marge_secteur)
                brute = distance_lidar(dernier_scan, secteur)
                distance, acceptee = filtre.maj(brute)
        else:
            filtre.reinitialiser()

        plume.writerow([
            f"{t_rel:.3f}", len(pistes),
            nouvel_id if nouvel_id is not None else "",
            u, v,
            f"{math.degrees(azimut):.2f}" if retenue is not None else "",
            f"{distance:.3f}" if distance is not None else "",
            conf, motif, f"{ms:.1f}",
        ])

        if not args.sans_video:
            annotee = annoter(image, pistes, retenue, motif, distance,
                              acceptee, ms, t_rel)
            if videographe is None:
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                videographe = cv2.VideoWriter(chemin_video, codec, args.fps,
                                              (largeur, hauteur))
            videographe.write(annotee)

        if n_images % 100 == 0:
            print(f"  {n_images} images...")

    fichier.close()
    if videographe is not None:
        videographe.release()

    # -- fichier des pistes -------------------------------------------------
    with open(chemin_pistes, "w", newline="") as f:
        p2 = csv.writer(f)
        p2.writerow(["id", "premiere_vue_s", "derniere_vue_s",
                     "duree_s", "n_images"])
        for pid, (t_deb, t_fin, n) in sorted(vie_pistes.items()):
            p2.writerow([pid, f"{t_deb:.2f}", f"{t_fin:.2f}",
                         f"{t_fin - t_deb:.2f}", n])

    # -- resume -------------------------------------------------------------
    ecoule = time.time() - debut
    print("\n" + "=" * 68)
    print("RESUME — YOLO + " + args.tracker.replace(".yaml", "").upper())
    print("=" * 68)
    print(f"Modele                 : {os.path.basename(args.modele)}, "
          f"imgsz={args.imgsz}, conf={args.conf}")
    print(f"Selection              : n_confirmation={args.n_confirmation}, "
          f"n_abandon={args.n_abandon}")
    print(f"Images traitees        : {n_images}")
    if n_images:
        print(f"Au moins une personne  : {n_avec_personne} "
              f"({100.0 * n_avec_personne / n_images:.1f} %)")
        print(f"Cible verrouillee      : {n_verrouillees} "
              f"({100.0 * n_verrouillees / n_images:.1f} %)")
    print(f"Personnes simultanees  : {max_personnes} au maximum")
    if durees_ms:
        moy = statistics.mean(durees_ms)
        print(f"Inference              : {moy:.1f} ms "
              f"({1000.0 / moy:.1f} FPS)")

    print(f"\nPistes distinctes creees : {len(vie_pistes)}")
    print("  Une piste par personne serait l'ideal. Un nombre superieur")
    print("  signale des reattributions d'identifiant.")

    print(f"\nCHANGEMENTS D'IDENTITE DE LA CIBLE : {len(changements)}")
    if changements:
        for t, ancien, nouveau in changements:
            print(f"    t={t:6.2f}s   #{ancien} -> #{nouveau}")
    else:
        print("    aucun : la cible a conserve son identifiant "
              "sur toute la sequence.")

    if abandons:
        print(f"\nAbandons de piste : {len(abandons)}")
        for t, pid in abandons:
            print(f"    t={t:6.2f}s   piste #{pid} perdue")

    print(f"\nDuree du traitement : {ecoule:.1f} s")
    print(f"\nCSV images : {chemin_csv}")
    print(f"CSV pistes : {chemin_pistes}")
    if not args.sans_video:
        print(f"Video      : {chemin_video}")


if __name__ == "__main__":
    main()
