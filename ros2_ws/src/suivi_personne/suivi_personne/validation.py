#!/usr/bin/env python3
"""
Validation des detections MediaPipe Pose.

Pourquoi ce module est necessaire
---------------------------------
BlazePose, le modele derriere MediaPipe Pose, utilise un detecteur de VISAGE
comme substitut a un detecteur de personne (Bazarevsky et al., 2020). Ses
auteurs posent explicitement l'hypothese que la tete est toujours visible,
hypothese valide pour la realite augmentee mais pas pour un robot suiveur.

Deux consequences directes :

  - Tout motif contraste ressemblant a un visage (poignee, prise, motif de
    tissu) declenche le detecteur. Le modele de landmarks est ensuite
    CONTRAINT de produire 33 points dans la region proposee : il ne peut pas
    repondre "il n'y a personne ici". Il fabrique donc un squelette arbitraire,
    instable d'une image a l'autre puisqu'ancre sur aucune structure reelle.

  - Le detecteur suppose le visage visible, alors qu'une personne suivie
    marche de dos.

La parade suit le paradigme tracking-by-detection : aucune detection isolee ne
fait foi, seule la coherence sur plusieurs images compte (min_hits de SORT,
n_init de DeepSORT).

Trois niveaux de filtrage
-------------------------
1. Vraisemblance structurelle : un squelette issu de bruit viole les
   proportions anatomiques (bras asymetriques, torse aberrant, taille
   degeneree). Cout de calcul negligeable.
2. Continuite spatiale : une personne ne se teleporte pas d'une image a
   l'autre. Un faux positif erratique, si.
3. Confirmation M-parmi-N : il faut N images plausibles consecutives pour
   declarer une cible, et M images manquees pour l'abandonner. C'est le
   filtre le plus efficace contre les faux positifs intermittents.

Le prix a payer est une latence d'etablissement de N images, soit environ
150 ms a 30 Hz. A documenter dans le rapport comme compromis explicite entre
reactivite et robustesse.
"""

import math

# Indices des landmarks MediaPipe Pose utilises ici.
LM_NEZ = 0
LM_EPAULE_G, LM_EPAULE_D = 11, 12
LM_COUDE_G, LM_COUDE_D = 13, 14
LM_POIGNET_G, LM_POIGNET_D = 15, 16
LM_HANCHE_G, LM_HANCHE_D = 23, 24

LM_TORSE = (LM_EPAULE_G, LM_EPAULE_D, LM_HANCHE_G, LM_HANCHE_D)


def _distance(a, b, largeur, hauteur):
    """Distance en pixels entre deux landmarks normalises."""
    dx = (a.x - b.x) * largeur
    dy = (a.y - b.y) * hauteur
    return math.hypot(dx, dy)


class ValidateurCible:
    """Filtre les detections MediaPipe avant publication.

    Utilisation :
        validateur = ValidateurCible()
        etat = validateur.evaluer(reperes, u, v, largeur, hauteur)
        if etat.confirmee:
            ...publier la cible...

    L'objet `etat` porte aussi le motif de rejet, ce qui permet de l'afficher
    dans le flux de supervision et de quantifier, dans le rapport, quel
    critere elimine quelle proportion de fausses detections.
    """

    class Etat:
        __slots__ = ("plausible", "confirmee", "motif", "confiance")

        def __init__(self, plausible, confirmee, motif, confiance):
            self.plausible = plausible
            self.confirmee = confirmee
            self.motif = motif
            self.confiance = confiance

    def __init__(self,
                 visibilite_torse_min=0.65,
                 largeur_epaules_min_px=18.0,
                 ratio_bras_max=2.5,
                 ratio_torse=(0.4, 6.0),
                 deplacement_max_ratio=0.15,
                 n_confirmation=5,
                 n_abandon=8):
        """
        visibilite_torse_min  : visibilite moyenne exigee sur epaules + hanches
        largeur_epaules_min_px: rejette les squelettes degeneres
        ratio_bras_max        : asymetrie tolereee entre bras gauche et droit
        ratio_torse           : bornes de hauteur_torse / largeur_epaules
        deplacement_max_ratio : deplacement max de l'ancre par image, en
                                fraction de la largeur d'image
        n_confirmation        : images plausibles consecutives avant validation
        n_abandon             : images non plausibles avant abandon
        """
        self.visibilite_torse_min = visibilite_torse_min
        self.largeur_epaules_min_px = largeur_epaules_min_px
        self.ratio_bras_max = ratio_bras_max
        self.ratio_torse = ratio_torse
        self.deplacement_max_ratio = deplacement_max_ratio
        self.n_confirmation = n_confirmation
        self.n_abandon = n_abandon

        self.compteur_plausibles = 0
        self.compteur_manquees = 0
        self.confirmee = False
        self.derniere_ancre = None

        # Statistiques cumulees, utiles pour le chapitre resultats.
        self.motifs = {}

    # -- niveau 1 : vraisemblance structurelle ----------------------------

    def _verifier_structure(self, reperes, largeur, hauteur):
        """Renvoie (plausible, motif, confiance)."""
        visibilites = [reperes[i].visibility for i in LM_TORSE]
        confiance = sum(visibilites) / len(visibilites)

        if confiance < self.visibilite_torse_min:
            return False, "visibilite torse faible", confiance

        eg, ed = reperes[LM_EPAULE_G], reperes[LM_EPAULE_D]
        hg, hd = reperes[LM_HANCHE_G], reperes[LM_HANCHE_D]

        largeur_epaules = _distance(eg, ed, largeur, hauteur)
        if largeur_epaules < self.largeur_epaules_min_px:
            return False, "squelette trop petit", confiance

        # Hauteur du torse : milieu des epaules au milieu des hanches.
        milieu_ep_y = (eg.y + ed.y) / 2.0 * hauteur
        milieu_ha_y = (hg.y + hd.y) / 2.0 * hauteur
        milieu_ep_x = (eg.x + ed.x) / 2.0 * largeur
        milieu_ha_x = (hg.x + hd.x) / 2.0 * largeur
        hauteur_torse = math.hypot(milieu_ha_x - milieu_ep_x,
                                   milieu_ha_y - milieu_ep_y)

        ratio = hauteur_torse / largeur_epaules
        # De face le ratio vaut environ 1 a 1.5 ; de profil la largeur
        # d'epaules s'ecrase et le ratio monte. Les bornes sont donc larges :
        # ce test ecarte les squelettes absurdes, pas les poses inhabituelles.
        if not (self.ratio_torse[0] <= ratio <= self.ratio_torse[1]):
            return False, f"torse invraisemblable (ratio {ratio:.1f})", confiance

        # Symetrie des bras : un squelette fabrique sur du bruit produit
        # typiquement des membres de longueurs tres differentes.
        bras_g = (_distance(reperes[LM_EPAULE_G], reperes[LM_COUDE_G],
                            largeur, hauteur)
                  + _distance(reperes[LM_COUDE_G], reperes[LM_POIGNET_G],
                              largeur, hauteur))
        bras_d = (_distance(reperes[LM_EPAULE_D], reperes[LM_COUDE_D],
                            largeur, hauteur)
                  + _distance(reperes[LM_COUDE_D], reperes[LM_POIGNET_D],
                              largeur, hauteur))

        # Les bras ne sont testes que s'ils sont declares visibles : une main
        # hors champ ou dans une poche n'est pas une anomalie.
        bras_visibles = min(reperes[LM_POIGNET_G].visibility,
                            reperes[LM_POIGNET_D].visibility) > 0.5
        if bras_visibles and min(bras_g, bras_d) > 1.0:
            asymetrie = max(bras_g, bras_d) / min(bras_g, bras_d)
            if asymetrie > self.ratio_bras_max:
                return (False, f"bras asymetriques ({asymetrie:.1f}x)",
                        confiance)

        return True, "", confiance

    # -- niveau 2 : continuite spatiale -----------------------------------

    def _verifier_continuite(self, u, v, largeur):
        if self.derniere_ancre is None:
            return True, ""

        du = u - self.derniere_ancre[0]
        dv = v - self.derniere_ancre[1]
        deplacement = math.hypot(du, dv)
        seuil = self.deplacement_max_ratio * largeur

        if deplacement > seuil:
            return False, f"saut de {deplacement:.0f} px"
        return True, ""

    # -- niveau 3 : confirmation temporelle -------------------------------

    def evaluer(self, reperes, u, v, largeur, hauteur):
        """Evalue une detection et met a jour l'etat de confirmation."""
        if reperes is None:
            return self._sur_absence("aucune detection")

        plausible, motif, confiance = self._verifier_structure(
            reperes, largeur, hauteur)

        if plausible:
            continue_ok, motif_continuite = self._verifier_continuite(
                u, v, largeur)
            if not continue_ok:
                plausible = False
                motif = motif_continuite

        if not plausible:
            self._compter(motif)
            return self._sur_absence(motif)

        # Detection plausible.
        self.derniere_ancre = (u, v)
        self.compteur_manquees = 0
        self.compteur_plausibles += 1

        if not self.confirmee and self.compteur_plausibles >= self.n_confirmation:
            self.confirmee = True

        motif_attente = ""
        if not self.confirmee:
            motif_attente = (f"confirmation {self.compteur_plausibles}"
                             f"/{self.n_confirmation}")

        return self.Etat(True, self.confirmee, motif_attente, confiance)

    def _sur_absence(self, motif):
        self.compteur_plausibles = 0
        self.compteur_manquees += 1

        if self.confirmee and self.compteur_manquees >= self.n_abandon:
            self.confirmee = False
            self.derniere_ancre = None
        elif not self.confirmee:
            self.derniere_ancre = None

        # Tant que la piste reste confirmee malgre quelques images manquees,
        # on la maintient : c'est la persistance qui evite de repartir en
        # recherche pour une detection ratee isolee.
        return self.Etat(False, self.confirmee, motif, 0.0)

    def _compter(self, motif):
        cle = motif.split("(")[0].strip()
        self.motifs[cle] = self.motifs.get(cle, 0) + 1

    def statistiques(self):
        """Repartition des motifs de rejet, pour le chapitre resultats."""
        total = sum(self.motifs.values())
        if total == 0:
            return "aucun rejet"
        parts = sorted(self.motifs.items(), key=lambda kv: -kv[1])
        return "  ".join(f"{m}: {n} ({100.0 * n / total:.0f} %)"
                         for m, n in parts)

    def reinitialiser(self):
        self.compteur_plausibles = 0
        self.compteur_manquees = 0
        self.confirmee = False
        self.derniere_ancre = None
