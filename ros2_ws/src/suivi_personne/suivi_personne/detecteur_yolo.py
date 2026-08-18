#!/usr/bin/env python3
"""
Noeud de detection de personne par YOLO, avec suivi d'identite ByteTrack.

Publie exactement le meme message Cible que le detecteur MediaPipe : le
controleur ne voit aucune difference, et les deux approches sont donc
comparables sur des donnees et un code de fusion identiques.

Ce que cette approche apporte par rapport a MediaPipe
-----------------------------------------------------
MediaPipe Pose ne suit qu'une seule personne, et son detecteur est un
detecteur de visage detourne (Bazarevsky et al., 2020) qui suppose la tete
visible : hypothese fragile pour un robot suivant quelqu'un de dos.

YOLO detecte toutes les personnes de la scene, et ByteTrack (Zhang et al.,
2022) leur attribue un identifiant stable d'une image a l'autre. Cela permet
de VERROUILLER une cible et de la distinguer d'une autre personne qui la
croise, ce que le prototype MediaPipe ne sait pas faire.

Politique d'acquisition et de verrouillage
------------------------------------------
Acquisition : parmi les personnes dont le centre tombe dans la bande
centrale de l'image, on retient la boite la plus grande, donc la plus proche.
Le raisonnement est simple : la personne a suivre est celle qui se place
devant le robot.

Verrouillage : l'identifiant retenu doit etre observe n_confirmation fois de
suite avant d'etre adopte, ce qui elimine les detections fugaces. Il est
abandonne apres n_abandon images sans reapparition, ce qui evite de repartir
en acquisition pour une image ratee.

Une fois verrouille, l'identifiant prime : meme si une autre personne passe
plus pres ou plus au centre, la cible reste la meme. C'est precisement la
propriete recherchee.
"""

import math
import time

import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, LaserScan
from std_msgs.msg import String
from ultralytics import YOLO

from suivi_msgs.msg import Cible
from suivi_personne import fusion
from suivi_personne.flux import ServeurFlux

# PyTorch et OpenCV reclament par defaut tous les coeurs disponibles. Avec
# deux noeuds d'inference simultanes sur huit threads, cette concurrence coute
# plus qu'elle ne rapporte : chaque processus passe son temps a se disputer
# les coeurs de l'autre, et la boucle de commande en patit. Un partage
# explicite donne une latence nettement plus stable qu'un partage subi.
torch.set_num_threads(4)
cv2.setNumThreads(2)

CLASSE_PERSONNE = 0  # indice COCO

COULEURS_ETAT = {
    "RECHERCHE": (0, 165, 255),
    "ATTENTE": (255, 140, 90),
    "SUIVI": (0, 255, 0),
    "ARRET": (0, 0, 255),
    "?": (180, 180, 180),
    "PAUSE": (255, 0, 255)
}


class SelecteurCible:
    """Choisit une piste a suivre parmi les personnes detectees, et s'y tient.

    Sans cette logique, le robot changerait de cible des qu'une personne
    passe devant lui. Le verrouillage sur un identifiant ByteTrack est ce qui
    transforme une detection multi-personnes en suivi d'un individu.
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
        """pistes : liste de dicts {id, x1, y1, x2, y2, conf, aire}.

        Renvoie (piste_retenue_ou_None, etat_texte).
        """
        par_id = {p["id"]: p for p in pistes if p["id"] is not None}

        # -- cible deja verrouillee ---------------------------------------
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

        # -- acquisition ---------------------------------------------------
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

        # La boite la plus grande est la personne la plus proche du robot.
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


class DetecteurYolo(Node):

    def __init__(self):
        super().__init__("detecteur_yolo")

        self.declare_parameter("topic_couleur",
                               "/camera/color/image_raw/compressed")
        self.declare_parameter("topic_info", "/camera/color/camera_info")
        self.declare_parameter("topic_scan", "/scan")

        # -- modele ---------------------------------------------------------
        self.declare_parameter("modele", "/opt/modeles/yolov8n.pt")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("imgsz", 320)
        self.declare_parameter("seuil_conf", 0.5)
        self.declare_parameter("tracker", "bytetrack.yaml")

        # -- selection de cible ---------------------------------------------
        self.declare_parameter("bande_centrale", 0.6)
        self.declare_parameter("n_confirmation", 5)
        self.declare_parameter("n_abandon", 15)

        # -- fusion LiDAR ----------------------------------------------------
        self.declare_parameter("marge_secteur_deg", 2.0)
        self.declare_parameter("tolerance_groupe_m", 0.30)
        self.declare_parameter("min_points_groupe", 2)
        self.declare_parameter("filtre_taille", 15)
        self.declare_parameter("filtre_seuil_saut_m", 0.8)

        # -- supervision -----------------------------------------------------
        self.declare_parameter("port_flux", 5000)
        self.declare_parameter("flux_actif", True)
        self.declare_parameter("flux_hz", 10.0)
        self.declare_parameter("flux_echelle", 0.75)
        self.declare_parameter("flux_qualite", 95)

        p = self.get_parameter
        self.imgsz = p("imgsz").value
        self.seuil_conf = p("seuil_conf").value
        self.tracker = p("tracker").value
        self.device = p("device").value
        self.marge_secteur = math.radians(p("marge_secteur_deg").value)
        self.tolerance_groupe = p("tolerance_groupe_m").value
        self.min_points = p("min_points_groupe").value
        self.flux_actif = p("flux_actif").value

        chemin_modele = p("modele").value
        self.get_logger().info(f"Chargement du modele {chemin_modele}...")
        self.modele = YOLO(chemin_modele)

        self.selecteur = SelecteurCible(
            bande_centrale=p("bande_centrale").value,
            n_confirmation=p("n_confirmation").value,
            n_abandon=p("n_abandon").value,
        )
        self.filtre = fusion.FiltreDistance(
            taille=p("filtre_taille").value,
            seuil_saut=p("filtre_seuil_saut_m").value,
        )

        self.fx = None
        self.cx = None
        self.dernier_scan = None
        self.etat_controleur = "?"
        self.motif = ""

        self.n_images = 0
        self.n_personnes = 0
        self.n_verrouillees = 0
        self.durees_ms = []
        self.cumul = [0, 0, 0]  # images, avec personne, verrouillees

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
            self.flux = ServeurFlux(port=p("port_flux").value,
                                    hz_max=p("flux_hz").value,
                                    echelle=p("flux_echelle").value,
                                    qualite=p("flux_qualite").value)
            self.get_logger().info(f"Flux MJPEG : {self.flux.demarrer()}")

        self.create_timer(5.0, self.journal_periodique)
        self.get_logger().info(
            f"Detecteur YOLO demarre (device={self.device}, "
            f"imgsz={self.imgsz}, tracker={self.tracker}).")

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
            moy = (sum(self.durees_ms) / len(self.durees_ms)
                   if self.durees_ms else 0.0)
            self.get_logger().info(
                f"{self.n_images} img | personne detectee "
                f"{100.0 * self.n_personnes / self.n_images:.0f} % | "
                f"cible verrouillee "
                f"{100.0 * self.n_verrouillees / self.n_images:.0f} % | "
                f"inference {moy:.1f} ms | etat {self.etat_controleur}")
        self.cumul[0] += self.n_images
        self.cumul[1] += self.n_personnes
        self.cumul[2] += self.n_verrouillees
        self.n_images = self.n_personnes = self.n_verrouillees = 0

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

        t0 = time.perf_counter()
        resultats = self.modele.track(
            image,
            persist=True,              # conserve les pistes entre les appels
            classes=[CLASSE_PERSONNE],
            conf=self.seuil_conf,
            imgsz=self.imgsz,
            tracker=self.tracker,
            device=self.device,
            verbose=False,
        )
        self.durees_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(self.durees_ms) > 200:
            self.durees_ms.pop(0)

        pistes = self.extraire_pistes(resultats)
        if pistes:
            self.n_personnes += 1

        retenue, self.motif = self.selecteur.choisir(pistes, largeur)

        cible = Cible()
        cible.header = msg.header
        cible.source = "yolo"
        cible.largeur_image = largeur
        cible.hauteur_image = hauteur
        cible.valide = False
        cible.distance = -1.0

        if retenue is not None:
            self.n_verrouillees += 1
            u = int(round((retenue["x1"] + retenue["x2"]) / 2.0))
            v = int(round((retenue["y1"] + retenue["y2"]) / 2.0))

            cible.valide = True
            cible.u = u
            cible.v = v
            cible.azimut = float(fusion.azimut_depuis_pixel(u, self.fx, self.cx))
            cible.confiance = float(retenue["conf"])

            # Les bords de la boite donnent directement l'empreinte de la
            # cible. C'est plus robuste que l'ecartement des hanches employe
            # avec MediaPipe, qui s'ecrase quand la personne est de profil.
            secteur = fusion.secteur_depuis_bornes(
                retenue["x1"], retenue["x2"], self.fx, self.cx,
                self.marge_secteur)
            brute = fusion.distance_lidar(
                self.dernier_scan, secteur,
                self.tolerance_groupe, self.min_points)
            filtree, acceptee = self.filtre.maj(brute)
            cible.distance = float(filtree) if filtree is not None else -1.0
        else:
            self.filtre.reinitialiser()
            acceptee = False

        self.pub_cible.publish(cible)

        if self.flux is not None:
            self.flux.publier(
                self.annoter(image, pistes, retenue, cible, acceptee))

    def extraire_pistes(self, resultats):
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

    # -- affichage ---------------------------------------------------------

    def annoter(self, image, pistes, retenue, cible, acceptee):
        hauteur, largeur = image.shape[:2]

        cv2.line(image, (largeur // 2, 0), (largeur // 2, hauteur), (90, 90, 90), 1)

        # Bande centrale d'acquisition, utile pour comprendre les choix.
        if self.selecteur.id_verrouille is None:
            demi = int(self.selecteur.bande_centrale * largeur / 2.0)
            cv2.rectangle(image, (largeur // 2 - demi, 0),
                          (largeur // 2 + demi, hauteur), (70, 70, 120), 1)

        id_cible = self.selecteur.id_verrouille
        for p in pistes:
            est_cible = retenue is not None and p["id"] == retenue["id"]
            couleur = (0, 255, 0) if est_cible else (140, 140, 140)
            epaisseur = 2 if est_cible else 1
            cv2.rectangle(image, (int(p["x1"]), int(p["y1"])),
                          (int(p["x2"]), int(p["y2"])), couleur, epaisseur)
            etiquette = f"#{p['id']} {p['conf']:.2f}"
            cv2.putText(image, etiquette, (int(p["x1"]), int(p["y1"]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, couleur, 1)

        bandeau = image.copy()
        cv2.rectangle(bandeau, (0, 0), (largeur, 46), (0, 0, 0), -1)
        cv2.addWeighted(bandeau, 0.55, image, 0.45, 0, image)

        couleur_etat = COULEURS_ETAT.get(self.etat_controleur,
                                         COULEURS_ETAT["?"])
        cv2.putText(image, self.etat_controleur, (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur_etat, 2)

        ms = self.durees_ms[-1] if self.durees_ms else 0.0
        cv2.putText(image, f"{ms:.0f} ms  n={len(pistes)}",
                    (largeur - 120, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (200, 200, 200), 1)

        if cible.valide:
            cv2.drawMarker(image, (cible.u, cible.v), (0, 255, 0),
                           cv2.MARKER_CROSS, 18, 2)
            cv2.line(image, (largeur // 2, cible.v), (cible.u, cible.v),
                     (255, 255, 0), 1)
            txt_d = f"{cible.distance:.2f} m" if cible.distance > 0 else "--"
            marque = "" if acceptee else "  (dist. rejetee)"
            cv2.putText(image,
                        f"#{id_cible}  az={math.degrees(cible.azimut):+.1f}deg"
                        f"  d={txt_d}{marque}",
                        (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 0) if acceptee else (0, 165, 255), 1)
        else:
            cv2.putText(image, self.motif, (8, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 255), 1)

        return image

    # -- arret -------------------------------------------------------------

    def bilan(self):
        images = self.cumul[0] + self.n_images
        personnes = self.cumul[1] + self.n_personnes
        verrouillees = self.cumul[2] + self.n_verrouillees
        if images == 0:
            return
        moy = (sum(self.durees_ms) / len(self.durees_ms)
               if self.durees_ms else 0.0)
        self.get_logger().info("--- BILAN ---")
        self.get_logger().info(f"Images traitees        : {images}")
        self.get_logger().info(
            f"Au moins une personne  : {personnes} "
            f"({100.0 * personnes / images:.1f} %)")
        self.get_logger().info(
            f"Cible verrouillee      : {verrouillees} "
            f"({100.0 * verrouillees / images:.1f} %)")
        self.get_logger().info(
            f"Inference (200 dern.)  : {moy:.1f} ms "
            f"({1000.0 / moy:.1f} FPS)" if moy > 0 else "")

    def destroy_node(self):
        self.bilan()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    noeud = DetecteurYolo()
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
