#!/usr/bin/env python3
"""
Noeud de detection de personne par MediaPipe Pose.  (version 3)

Publie des messages Cible, exactement comme le detecteur YOLO. La geometrie
et l'estimation de distance sont deleguees au module fusion, partage entre
les deux approches : c'est ce qui garantit qu'une comparaison entre elles
porte bien sur les detecteurs et non sur deux implementations de fusion.

Ce detecteur ne fournit donc que deux choses :
  - un point d'ancrage (milieu des hanches, repli epaules puis nez)
  - les bornes horizontales de la cible (ecartement des hanches)

Limites structurelles de l'approche, a garder en tete
-----------------------------------------------------
BlazePose emploie un detecteur de VISAGE comme substitut a un detecteur de
personne (Bazarevsky et al., 2020), en supposant explicitement la tete
visible. Deux consequences : tout motif contraste peut declencher une fausse
detection, et le cas d'usage du robot suiveur (personne vue de dos) sort de
l'hypothese de conception. Le module validation attenue le premier point ;
le second est une limite de fond, mesurable mais non corrigeable ici.

MediaPipe Pose ne suit par ailleurs qu'une seule personne : il ne peut pas
distinguer la cible d'un passant. C'est ce que le detecteur YOLO apporte.
"""

import math

import cv2
import mediapipe as mp
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, LaserScan
from std_msgs.msg import String

from suivi_msgs.msg import Cible
from suivi_personne import fusion
from suivi_personne.flux import ServeurFlux
from suivi_personne.validation import ValidateurCible

LM_NEZ = 0
LM_EPAULE_G, LM_EPAULE_D = 11, 12
LM_HANCHE_G, LM_HANCHE_D = 23, 24

COULEURS_ETAT = {
    "RECHERCHE": (0, 165, 255),
    "ATTENTE": (255, 140, 90),
    "SUIVI": (0, 255, 0),
    "ARRET": (0, 0, 255),
    "?": (180, 180, 180),
}


class DetecteurMediaPipe(Node):

    def __init__(self):
        super().__init__("detecteur_mediapipe")

        self.declare_parameter("topic_couleur",
                               "/camera/color/image_raw/compressed")
        self.declare_parameter("topic_info", "/camera/color/camera_info")
        self.declare_parameter("topic_scan", "/scan")

        # -- MediaPipe -------------------------------------------------------
        self.declare_parameter("complexite", 0)
        self.declare_parameter("seuil_detection", 0.70)
        self.declare_parameter("seuil_suivi", 0.70)
        self.declare_parameter("seuil_visibilite", 0.5)

        # -- validation ------------------------------------------------------
        self.declare_parameter("validation_active", True)
        self.declare_parameter("n_confirmation", 5)
        self.declare_parameter("n_abandon", 8)
        self.declare_parameter("visibilite_torse_min", 0.65)
        self.declare_parameter("deplacement_max_ratio", 0.15)

        # -- fusion LiDAR ----------------------------------------------------
        self.declare_parameter("marge_secteur_deg", 2.0)
        self.declare_parameter("tolerance_groupe_m", 0.30)
        self.declare_parameter("min_points_groupe", 2)
        self.declare_parameter("filtre_taille", 15)
        self.declare_parameter("filtre_seuil_saut_m", 0.8)

        # -- supervision -----------------------------------------------------
        self.declare_parameter("port_flux", 5000)
        self.declare_parameter("flux_actif", True)

        p = self.get_parameter
        self.seuil_visibilite = p("seuil_visibilite").value
        self.marge_secteur = math.radians(p("marge_secteur_deg").value)
        self.tolerance_groupe = p("tolerance_groupe_m").value
        self.min_points = p("min_points_groupe").value
        self.flux_actif = p("flux_actif").value
        self.validation_active = p("validation_active").value

        self.filtre = fusion.FiltreDistance(
            taille=p("filtre_taille").value,
            seuil_saut=p("filtre_seuil_saut_m").value,
        )
        self.validateur = ValidateurCible(
            visibilite_torse_min=p("visibilite_torse_min").value,
            deplacement_max_ratio=p("deplacement_max_ratio").value,
            n_confirmation=p("n_confirmation").value,
            n_abandon=p("n_abandon").value,
        )

        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=p("complexite").value,
            min_detection_confidence=p("seuil_detection").value,
            min_tracking_confidence=p("seuil_suivi").value,
        )
        self.dessin = mp.solutions.drawing_utils
        self.styles = mp.solutions.drawing_styles

        self.fx = None
        self.cx = None
        self.dernier_scan = None
        self.etat_controleur = "?"
        self.motif_rejet = ""

        # Ancres brutes et cibles confirmees comptees separement : une seule
        # execution fournit ainsi la comparaison avant / apres validation.
        self.n_images = 0
        self.n_ancres = 0
        self.n_confirmees = 0
        self.cumul = [0, 0, 0]

        qos_capteur = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(CompressedImage, p("topic_couleur").value,
                                 self.sur_image, qos_capteur)
        self.create_subscription(CameraInfo, p("topic_info").value,
                                 self.sur_info, qos_capteur)
        self.create_subscription(LaserScan, p("topic_scan").value,
                                 self.sur_scan, qos_capteur)
        self.create_subscription(String, "/suivi/etat", self.sur_etat, 10)

        self.pub_cible = self.create_publisher(Cible, "/cible", 10)

        self.flux = None
        if self.flux_actif:
            self.flux = ServeurFlux(port=p("port_flux").value)
            self.get_logger().info(f"Flux MJPEG : {self.flux.demarrer()}")

        self.create_timer(5.0, self.journal_periodique)
        self.get_logger().info(
            f"Detecteur MediaPipe demarre (validation "
            f"{'active' if self.validation_active else 'DESACTIVEE'}).")

    # -- callbacks ---------------------------------------------------------

    def sur_info(self, msg):
        if self.fx is None:
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.get_logger().info(
                f"Intrinseques recues : fx={self.fx:.1f} cx={self.cx:.1f}")

    def sur_scan(self, msg):
        self.dernier_scan = msg

    def sur_etat(self, msg):
        self.etat_controleur = msg.data

    def journal_periodique(self):
        if self.n_images:
            self.get_logger().info(
                f"{self.n_images} img | ancres brutes "
                f"{100.0 * self.n_ancres / self.n_images:.0f} % | "
                f"confirmees {100.0 * self.n_confirmees / self.n_images:.0f} % "
                f"| etat {self.etat_controleur}")
            if self.validation_active:
                self.get_logger().info(
                    f"  rejets : {self.validateur.statistiques()}")
        self.cumul[0] += self.n_images
        self.cumul[1] += self.n_ancres
        self.cumul[2] += self.n_confirmees
        self.n_images = self.n_ancres = self.n_confirmees = 0

    # -- extraction --------------------------------------------------------

    def point_ancrage(self, reperes, largeur, hauteur):
        """Point d'ancrage stable : (u, v, origine) ou None.

        Les hanches forment un centre de masse approximatif, insensible au
        balancement des bras. Quand la personne est trop proche pour que le
        bassin reste cadre, on retombe sur les epaules puis sur le nez.
        """
        def visible(i):
            return reperes[i].visibility >= self.seuil_visibilite

        def milieu(a, b, nom):
            u = (reperes[a].x + reperes[b].x) / 2.0 * largeur
            v = (reperes[a].y + reperes[b].y) / 2.0 * hauteur
            return int(round(u)), int(round(v)), nom

        if visible(LM_HANCHE_G) and visible(LM_HANCHE_D):
            return milieu(LM_HANCHE_G, LM_HANCHE_D, "hanches")
        if visible(LM_EPAULE_G) and visible(LM_EPAULE_D):
            return milieu(LM_EPAULE_G, LM_EPAULE_D, "epaules")
        if visible(LM_NEZ):
            return (int(round(reperes[LM_NEZ].x * largeur)),
                    int(round(reperes[LM_NEZ].y * hauteur)), "nez")
        return None

    def bornes_cible(self, reperes, largeur):
        """Bornes horizontales de la cible, en pixels, ou None.

        Contrairement a la boite englobante de YOLO, l'ecartement des hanches
        s'ecrase quand la personne est de profil : le secteur devient alors
        trop etroit. C'est une difference structurelle entre les deux
        approches, a mentionner dans la comparaison.
        """
        for g, d in ((LM_HANCHE_G, LM_HANCHE_D), (LM_EPAULE_G, LM_EPAULE_D)):
            if (reperes[g].visibility >= self.seuil_visibilite
                    and reperes[d].visibility >= self.seuil_visibilite):
                ug = reperes[g].x * largeur
                ud = reperes[d].x * largeur
                return (min(ug, ud), max(ug, ud))
        return None

    # -- traitement --------------------------------------------------------

    def sur_image(self, msg):
        tampon = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(tampon, cv2.IMREAD_COLOR)
        if image is None:
            return

        hauteur, largeur = image.shape[:2]
        self.n_images += 1

        if self.fx is None:
            self.fx = fusion.focale_par_defaut(largeur)
            self.cx = largeur / 2.0

        resultats = self.pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        reperes = (resultats.pose_landmarks.landmark
                   if resultats.pose_landmarks is not None else None)

        ancre = bornes = None
        if reperes is not None:
            ancre = self.point_ancrage(reperes, largeur, hauteur)
            bornes = self.bornes_cible(reperes, largeur)
        if ancre is not None:
            self.n_ancres += 1

        if self.validation_active:
            u_test, v_test = (ancre[0], ancre[1]) if ancre else (0, 0)
            etat = self.validateur.evaluer(
                reperes if ancre is not None else None,
                u_test, v_test, largeur, hauteur)
            retenue = ancre is not None and etat.confirmee
            self.motif_rejet = etat.motif
            confiance = etat.confiance
        else:
            retenue = ancre is not None
            self.motif_rejet = ""
            confiance = 0.5

        cible = Cible()
        cible.header = msg.header
        cible.source = "mediapipe"
        cible.largeur_image = largeur
        cible.hauteur_image = hauteur
        cible.valide = False
        cible.distance = -1.0

        acceptee = False
        if retenue:
            self.n_confirmees += 1
            u, v, _origine = ancre
            cible.valide = True
            cible.u = u
            cible.v = v
            cible.azimut = float(
                fusion.azimut_depuis_pixel(u, self.fx, self.cx))
            cible.confiance = float(confiance)

            secteur = None
            if bornes is not None:
                secteur = fusion.secteur_depuis_bornes(
                    bornes[0], bornes[1], self.fx, self.cx, self.marge_secteur)
            brute = fusion.distance_lidar(
                self.dernier_scan, secteur,
                self.tolerance_groupe, self.min_points)
            filtree, acceptee = self.filtre.maj(brute)
            cible.distance = float(filtree) if filtree is not None else -1.0
        else:
            self.filtre.reinitialiser()

        self.pub_cible.publish(cible)

        if self.flux is not None:
            self.flux.publier(
                self.annoter(image, resultats, ancre, cible, retenue, acceptee))

    # -- affichage ---------------------------------------------------------

    def annoter(self, image, resultats, ancre, cible, retenue, acceptee):
        hauteur, largeur = image.shape[:2]

        cv2.line(image, (largeur // 2, 0), (largeur // 2, hauteur),
                 (90, 90, 90), 1)

        if resultats.pose_landmarks is not None:
            self.dessin.draw_landmarks(
                image, resultats.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.styles.get_default_pose_landmarks_style())

        bandeau = image.copy()
        cv2.rectangle(bandeau, (0, 0), (largeur, 46), (0, 0, 0), -1)
        cv2.addWeighted(bandeau, 0.55, image, 0.45, 0, image)

        couleur = COULEURS_ETAT.get(self.etat_controleur, COULEURS_ETAT["?"])
        cv2.putText(image, self.etat_controleur, (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2)

        if retenue:
            cv2.drawMarker(image, (cible.u, cible.v), (0, 255, 0),
                           cv2.MARKER_CROSS, 18, 2)
            cv2.line(image, (largeur // 2, cible.v), (cible.u, cible.v),
                     (255, 255, 0), 1)
            txt_d = f"{cible.distance:.2f} m" if cible.distance > 0 else "--"
            marque = "" if acceptee else "  (dist. rejetee)"
            cv2.putText(image,
                        f"az={math.degrees(cible.azimut):+.1f}deg  d={txt_d}{marque}",
                        (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 0) if acceptee else (0, 165, 255), 1)
        else:
            if ancre is not None:
                cv2.drawMarker(image, (ancre[0], ancre[1]), (0, 0, 255),
                               cv2.MARKER_TILTED_CROSS, 16, 2)
            motif = self.motif_rejet or "aucune detection"
            cv2.putText(image, f"rejet : {motif}", (8, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 100, 255), 1)

        return image

    # -- arret -------------------------------------------------------------

    def bilan(self):
        images = self.cumul[0] + self.n_images
        ancres = self.cumul[1] + self.n_ancres
        confirmees = self.cumul[2] + self.n_confirmees
        if images == 0:
            return
        self.get_logger().info("--- BILAN ---")
        self.get_logger().info(f"Images traitees      : {images}")
        self.get_logger().info(
            f"Ancres brutes        : {ancres} "
            f"({100.0 * ancres / images:.1f} %)  <- sans validation")
        self.get_logger().info(
            f"Cibles confirmees    : {confirmees} "
            f"({100.0 * confirmees / images:.1f} %)  <- avec validation")
        if ancres:
            self.get_logger().info(
                f"Detections ecartees  : {ancres - confirmees} "
                f"({100.0 * (ancres - confirmees) / ancres:.1f} % des ancres)")
        if self.validation_active:
            self.get_logger().info(
                f"Motifs de rejet      : {self.validateur.statistiques()}")

    def destroy_node(self):
        self.bilan()
        self.pose.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    noeud = DetecteurMediaPipe()
    try:
        rclpy.spin(noeud)
    except KeyboardInterrupt:
        pass
    finally:
        noeud.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
