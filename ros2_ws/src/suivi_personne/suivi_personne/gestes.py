#!/usr/bin/env python3
"""
Classification de gestes a partir des 21 points de MediaPipe Hands.  (v3)

Deux gestes reconnus :
  STOP    main ouverte, doigts vers le HAUT -> arrete le suivi
  SUIVRE  main ouverte, doigts vers le BAS  -> reprend le suivi

Pourquoi ces deux gestes et pas d'autres
----------------------------------------
Le vocabulaire gestuel a ete determine par la mesure, pas choisi a priori.

Les essais sur la plateforme montrent que MediaPipe Hands detecte une main
ouverte jusqu'a environ 4 m de face et 3 m a contre-jour, mais peine
nettement sur une main fermee avec index tendu. Ce n'est pas un probleme de
resolution : c'est une propriete du detecteur de paume, qui cherche la region
de la paume et de ses articulations. Une main fermee offre une surface plus
compacte et moins de structure interne, donc un signal plus faible.

Le vocabulaire est donc bati sur le geste que le detecteur voit bien, et la
discrimination porte sur l'orientation de la main, grandeur qui se mesure de
facon stable des lors que la main est detectee.

Mesure de l'orientation
-----------------------
L'axe de la paume va du poignet a la base du majeur. Il decrit la direction
de la main independamment de la courbure des doigts, contrairement a un
vecteur passant par une extremite.

Retour au neutre
----------------
En baissant le bras apres un STOP, la main ouverte traverse l'orientation
"vers le bas" et declencherait un SUIVRE involontaire. Apres chaque emission,
le reconnaisseur exige donc d'observer plusieurs images sans geste avant
d'accepter la commande suivante. C'est l'equivalent gestuel d'un relachement
de bouton.

Confirmation temporelle
-----------------------
Un geste n'est valide qu'apres plusieurs images consecutives : une
classification isolee sur une main en mouvement n'a aucune valeur.

Attention : n_confirmation se compte en IMAGES TRAITEES, pas en secondes. Si
la cadence de traitement du noeud change, il faut l'ajuster en proportion
pour conserver la meme duree de maintien.

Topologie MediaPipe Hands :
     0     poignet
     1-4   pouce      (4  = extremite)
     5-8   index      (8  = extremite, 6 = articulation, 5 = base)
     9-12  majeur     (12 = extremite, 10 = articulation, 9 = base)
     13-16 annulaire
     17-20 auriculaire
"""

import math
import time

POIGNET = 0
BASE_MAJEUR = 9  # articulation metacarpo-phalangienne du majeur

# (extremite, articulation intermediaire, base) pour chaque doigt
INDEX = (8, 6, 5)
MAJEUR = (12, 10, 9)
ANNULAIRE = (16, 14, 13)
AURICULAIRE = (20, 18, 17)

DOIGTS_LONGS = (INDEX, MAJEUR, ANNULAIRE, AURICULAIRE)

AUCUN = ""
STOP = "STOP"
SUIVRE = "SUIVRE"


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def doigt_tendu(reperes, doigt, marge=1.05):
    """Vrai si l'extremite est plus loin du poignet que l'articulation.

    Formulation independante de l'orientation de la main, contrairement a une
    comparaison d'ordonnees qui supposerait la main verticale.
    """
    extremite, articulation, _base = doigt
    poignet = reperes[POIGNET]
    return (_dist(reperes[extremite], poignet)
            > marge * _dist(reperes[articulation], poignet))


def verticalite_paume(reperes):
    """Composante verticale de l'axe de la paume, dans [-1, 1].

    Vaut +1 quand la main pointe franchement vers le haut de l'image, -1 vers
    le bas, 0 a l'horizontale.
    """
    poignet = reperes[POIGNET]
    base = reperes[BASE_MAJEUR]
    dx = base.x - poignet.x
    dy = base.y - poignet.y          # y croit vers le bas de l'image
    norme = math.hypot(dx, dy)
    if norme < 1e-6:
        return 0.0
    return -dy / norme


def main_ouverte(reperes, n_min=3):
    """Vrai si au moins n_min des quatre doigts longs sont tendus.

    Le seuil est a trois et non quatre : un auriculaire partiellement replie
    est frequent et ne doit pas invalider le geste.
    """
    return sum(doigt_tendu(reperes, d) for d in DOIGTS_LONGS) >= n_min


def classifier(reperes, seuil_orientation=0.7, n_doigts_min=3):
    """Classe une main en STOP, SUIVRE ou AUCUN.

    seuil_orientation : composante verticale minimale de l'axe de la paume.
        A 0.7, la main doit etre a moins de 45 degres de la verticale ; a
        0.85, moins de 32 degres. Monter cette valeur reduit les
        declenchements involontaires au prix d'un geste plus exigeant.
    """
    if not main_ouverte(reperes, n_doigts_min):
        return AUCUN

    verticalite = verticalite_paume(reperes)
    if verticalite >= seuil_orientation:
        return STOP
    if verticalite <= -seuil_orientation:
        return SUIVRE
    return AUCUN


class ReconnaisseurGestes:
    """Classification avec confirmation temporelle et retour au neutre."""

    def __init__(self, n_confirmation=8, garde_s=1.0,
                 seuil_orientation=0.7, n_doigts_min=3, n_neutre=3):
        self.n_confirmation = n_confirmation
        self.garde_s = garde_s
        self.seuil_orientation = seuil_orientation
        self.n_doigts_min = n_doigts_min
        self.n_neutre = n_neutre

        self.candidat = AUCUN
        self.compteur = 0
        self.compteur_neutre = n_neutre   # neutre au demarrage
        self.attente_neutre = False
        self.t_dernier_emis = 0.0

    def maj(self, reperes):
        """Renvoie (geste_courant, geste_a_emettre, progression_texte).

        geste_courant  : classification de l'image, sans confirmation
        geste_a_emettre: geste confirme et autorise, sinon AUCUN
        """
        if reperes:
            courant = classifier(reperes, self.seuil_orientation,
                                 self.n_doigts_min)
        else:
            courant = AUCUN

        # -- suivi du neutre ----------------------------------------------
        if courant == AUCUN:
            self.compteur_neutre += 1
            if self.compteur_neutre >= self.n_neutre:
                self.attente_neutre = False
        else:
            self.compteur_neutre = 0

        # -- confirmation --------------------------------------------------
        if courant == self.candidat and courant != AUCUN:
            self.compteur += 1
        else:
            self.candidat = courant
            self.compteur = 1 if courant != AUCUN else 0

        if self.candidat == AUCUN:
            progression = ""
        elif self.attente_neutre:
            progression = f"{self.candidat} (relacher la main d'abord)"
        else:
            progression = f"{self.candidat} {self.compteur}/{self.n_confirmation}"

        # -- emission ------------------------------------------------------
        a_emettre = AUCUN
        if (self.candidat != AUCUN
                and not self.attente_neutre
                and self.compteur >= self.n_confirmation):
            maintenant = time.monotonic()
            if maintenant - self.t_dernier_emis >= self.garde_s:
                a_emettre = self.candidat
                self.t_dernier_emis = maintenant
                # Impose un retour au neutre : sans cela, baisser le bras
                # apres un STOP traverse l'orientation basse et declencherait
                # un SUIVRE involontaire.
                self.attente_neutre = True
                self.compteur = 0

        return courant, a_emettre, progression

    def reinitialiser(self):
        self.candidat = AUCUN
        self.compteur = 0
        self.compteur_neutre = self.n_neutre
        self.attente_neutre = False
