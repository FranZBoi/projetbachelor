#!/usr/bin/env python3
"""
Geometrie et estimation de distance, communes a tous les detecteurs.

Ce module existe pour une raison methodologique autant que pratique :
comparer MediaPipe a YOLO n'a de sens que si les deux emploient exactement
le meme code d'estimation de distance. Sans cette factorisation, on
comparerait deux implementations de fusion en meme temps que deux
detecteurs, et aucune conclusion ne serait attribuable.

Chaque detecteur ne fournit donc que deux choses :
  - un point d'ancrage dans l'image (pour l'azimut)
  - les bornes horizontales de la cible (pour le secteur LiDAR)

Tout le reste est ici.
"""

import math

import numpy as np

# ----------------------------------------------------------------------------
# GEOMETRIE DU MONTAGE
# ----------------------------------------------------------------------------

# Rotation entre le repere du LiDAR et celui du robot.
# Lue dans /tf_static : slamtec_rplidar_a2_link -> laser, lacet 180 deg.
# Valeur declaree par l'URDF, prefereee a l'estimation par balayage (-175 deg)
# que le secteur d'echantillonnage ne permettait pas de resoudre plus finement.
LIDAR_DECALAGE_RAD = math.radians(180)

# Decalage longitudinal LiDAR / centre optique couleur, obtenu en composant
# les transformations URDF dans base_link :
#   laser                      x = +0.020 m
#   camera_color_optical_frame x = -0.016 m
# Le LiDAR est 3.6 cm en avant et lit donc systematiquement moins.
LIDAR_AVANCE_M = 0.036

# Champ horizontal approximatif de l'Orbbec Astra, utilise seulement en repli
# tant que camera_info n'a pas ete recu.
FOV_HORIZONTAL_DEG = 60.0


def focale_par_defaut(largeur):
    """Focale approchee en pixels, en l'absence de camera_info."""
    return (largeur / 2.0) / math.tan(math.radians(FOV_HORIZONTAL_DEG / 2.0))


def azimut_depuis_pixel(u, fx, cx):
    """Abscisse image -> azimut robot, en radians, positif vers la gauche."""
    return -math.atan2(u - cx, fx)


def secteur_depuis_bornes(u_min, u_max, fx, cx, marge_rad):
    """Secteur angulaire couvrant la cible, avec une marge de part et d'autre.

    Deduire le secteur de l'empreinte reelle de la cible plutot que de fixer
    une ouverture constante est ce qui a supprime le biais de distance : un
    secteur fixe de +/-5 deg couvre 0.17 m a 1 m mais 0.61 m a 3.5 m, et
    finit par englober l'arriere-plan, toujours dans le meme sens puisque
    l'estimateur retient le groupe le plus proche.
    """
    a1 = azimut_depuis_pixel(u_min, fx, cx)
    a2 = azimut_depuis_pixel(u_max, fx, cx)
    return (min(a1, a2) - marge_rad, max(a1, a2) + marge_rad)


def distance_lidar(scan, secteur, tolerance_groupe=0.30, min_points=2):
    """Distance au groupe de faisceaux le plus proche dans le secteur vise.

    On isole le groupe le plus proche plutot que de prendre une mediane
    brute : dans un secteur couvrant la silhouette, une partie des faisceaux
    passe a cote de la personne et frappe le mur derriere elle. Une mediane
    basculerait sur l'arriere-plan des que la cible occupe moins de la moitie
    du secteur.

    Renvoie une distance en metres, ou None si aucune mesure exploitable.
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


# ----------------------------------------------------------------------------
# FILTRAGE TEMPOREL
# ----------------------------------------------------------------------------


class FiltreDistance:
    """Mediane glissante avec rejet des sauts invraisemblables.

    Deux phenomenes justifient ce filtre, tous deux mesures sur le bag de
    reference.

    La marche : le LiDAR balaie a hauteur de cheville, et la cheville avance
    puis recule autour du bassin a chaque foulee. La mesure oscille donc a
    environ 1 Hz autour de la distance au tronc. Sur un cycle complet l'effet
    s'annule (51 % de mesures plus courtes apres correction geometrique) :
    c'est de la dispersion, pas un biais, d'ou un ecart median de 0.37 m
    qu'une mediane sur une demi-seconde absorbe.

    Les occultations : quand les jambes passent derriere un meuble, le LiDAR
    mesure l'obstacle ou le mur au-dela pendant que la vision voit toujours
    le torse. Releve : 0.80 m vu par la profondeur contre 4.15 m par le
    LiDAR. Un tel saut est impossible a vitesse de marche, on le rejette.
    Apres trop de rejets consecutifs, on considere que c'est la reference qui
    a vieilli et on repart de zero.
    """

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
        """Ajoute une mesure, renvoie (distance_filtree_ou_None, acceptee)."""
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
