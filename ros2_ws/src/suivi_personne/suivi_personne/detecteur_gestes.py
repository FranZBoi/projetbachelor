#!/usr/bin/env python3
"""
Noeud de reconnaissance de gestes de la main.  (version 2, allegee)

Tourne dans le conteneur MediaPipe, en parallele du detecteur YOLO qui tourne
dans le sien. Les deux partagent le meme bus DDS : c'est un usage direct de ce
que ROS 2 permet, et cela evite de fusionner deux environnements Python aux
dependances lourdes et incompatibles.

Entrees  : /camera/color/image_raw/compressed, /cible
Sortie   : /geste  (std_msgs/String : "PAUME" ou "POINTAGE")

Le recadrage, point cle
-----------------------
A deux metres sur une image 640x480, une main occupe une trentaine de pixels :
MediaPipe Hands ne detecte rien a cette echelle. Le noeud recadre donc une
vignette autour de la cible et l'agrandit avant l'inference.

La taille du recadrage se deduit de la distance publiee dans le message Cible :
une personne d'environ 50 cm de large occupe fx * 0.5 / distance pixels. Le
recadrage vaut quelques fois cette largeur, decale vers le haut puisque les
mains se levent au-dessus du point d'ancrage, qui est le centre du torse.

Sans message Cible recent, le noeud retombe sur l'image entiere : moins
sensible, mais fonctionnel.

Maitrise de la charge
---------------------
Ce noeud partage le processeur avec le detecteur de suivi, dont depend la
boucle de commande. Trois mesures evitent qu'il ne l'affame :

  - la cadence de traitement est limitee (10 Hz par defaut). Un geste se
    maintient plusieurs centaines de millisecondes : l'analyser a 30 Hz ne
    l'identifie pas mieux, cela triple seulement le cout ;
  - OpenCV est limite a un thread, pour ne pas concurrencer PyTorch dans
    l'autre processus ;
  - le flux de supervision est plafonne et reduit avant encodage.

Les images ignorees ne sont meme pas decodees : c'est la que se fait
l'essentiel de l'economie.
"""

import math
import time

import cv2
import mediapipe as mp
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String

from suivi_msgs.msg import Cible
from suivi_personne import fusion
from suivi_personne.flux import ServeurFlux
from suivi_personne.gestes import AUCUN, STOP, SUIVRE, ReconnaisseurGestes

# Le detecteur de suivi utilise PyTorch, qui reclame plusieurs coeurs. Laisser
# OpenCV en paralleliser autant de son cote produit une concurrence qui degrade
# les deux processus.
cv2.setNumThreads(1)

COULEURS_GESTE = {
    STOP: (0, 120, 255),
    SUIVRE: (0, 255, 120),
    AUCUN: (170, 170, 170),
}

# Largeur typique d'un buste, pour dimensionner le recadrage (m).
LARGEUR_BUSTE_M = 0.50


class DetecteurGestes(Node):

    def __init__(self):
        super().__init__("detecteur_gestes")

        self.declare_parameter("topic_couleur",
                               "/camera/color/image_raw/compressed")
        self.declare_parameter("topic_info", "/camera/color/camera_info")

        # -- MediaPipe Hands -------------------------------------------------
        self.declare_parameter("complexite", 0)
        self.declare_parameter("seuil_detection", 0.55)
        self.declare_parameter("seuil_suivi", 0.5)
        self.declare_parameter("max_mains", 2)

        # -- recadrage -------------------------------------------------------
        self.declare_parameter("facteur_recadrage", 3.0)
        self.declare_parameter("decalage_haut", 0.5)
        self.declare_parameter("taille_traitement", 384)
        self.declare_parameter("timeout_cible_s", 0.5)

        self.declare_parameter("seuil_orientation", 0.7)
        self.declare_parameter("n_doigts_min", 3)
        self.declare_parameter("n_neutre", 3)
        self.declare_parameter("clahe_actif", True)
        self.declare_parameter("clahe_clip", 2.5)

        # -- classification --------------------------------------------------
        # n_confirmation est exprime en images traitees, pas en secondes :
        # a 10 Hz, quatre images font 0.4 s, soit la meme duree de maintien
        # qu'attendaient huit images a 20 Hz.
        self.declare_parameter("n_confirmation", 4)
        self.declare_parameter("garde_s", 2.0)
        self.declare_parameter("seuil_verticalite", 0.6)
        self.declare_parameter("seuil_paume", 0.7)

        # -- charge ----------------------------------------------------------
        self.declare_parameter("periode_traitement_s", 0.1)

        # -- supervision -----------------------------------------------------
        self.declare_parameter("port_flux", 5001)
        self.declare_parameter("flux_actif", True)
        self.declare_parameter("flux_hz", 8.0)
        self.declare_parameter("flux_echelle", 0.6)

        p = self.get_parameter
        self.facteur_recadrage = p("facteur_recadrage").value
        self.decalage_haut = p("decalage_haut").value
        self.taille_traitement = p("taille_traitement").value
        self.timeout_cible = p("timeout_cible_s").value
        self.flux_actif = p("flux_actif").value
        self.periode_traitement = p("periode_traitement_s").value

        self.mains = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=p("max_mains").value,
            model_complexity=p("complexite").value,
            min_detection_confidence=p("seuil_detection").value,
            min_tracking_confidence=p("seuil_suivi").value,
        )

        self.reconnaisseur = ReconnaisseurGestes(
            n_confirmation=p("n_confirmation").value,
            garde_s=p("garde_s").value,
            seuil_orientation=p("seuil_orientation").value,
            n_doigts_min=p("n_doigts_min").value,
            n_neutre=p("n_neutre").value,
        )

        # CLAHE plutot qu'une egalisation globale : le probleme est local.
        # Une main sombre devant un torse sombre, ou une silhouette a
        # contre-jour, ont assez de pixels mais pas assez de dynamique dans
        # la region qui compte. Une egalisation sur toute l'image ne corrige
        # que le niveau moyen ; CLAHE travaille par tuiles.
        self.clahe_actif = p("clahe_actif").value
        self.clahe = cv2.createCLAHE(clipLimit=p("clahe_clip").value,
                                     tileGridSize=(8, 8)) if self.clahe_actif else None

        self.fx = None
        self.cx = None
        self.derniere_cible = None
        self.t_derniere_cible = 0.0
        self.geste_courant = AUCUN
        self.progression = ""
        self.n_images = 0
        self.n_traitees = 0
        self.n_mains = 0
        self.durees_ms = []
        self._t_dernier_traitement = 0.0

        qos_capteur = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(CompressedImage, p("topic_couleur").value,
                                 self.sur_image, qos_capteur)
        self.create_subscription(CameraInfo, p("topic_info").value,
                                 self.sur_info, qos_capteur)
        self.create_subscription(Cible, "/cible", self.sur_cible, 10)

        self.pub_geste = self.create_publisher(String, "/geste", 10)

        self.flux = None
        if self.flux_actif:
            self.flux = ServeurFlux(port=p("port_flux").value,
                                    hz_max=p("flux_hz").value,
                                    echelle=p("flux_echelle").value)
            self.get_logger().info(f"Flux gestes : {self.flux.demarrer()}")

        self.create_timer(5.0, self.journal_periodique)
        cadence = ("sans limitation" if self.periode_traitement <= 0.0
                   else f"a {1.0 / self.periode_traitement:.0f} Hz max")
        self.get_logger().info(f"Detecteur de gestes demarre (traitement {cadence}).")

    # -- callbacks ---------------------------------------------------------

    def sur_info(self, msg):
        if self.fx is None:
            self.fx = msg.k[0]
            self.cx = msg.k[2]

    def sur_cible(self, msg):
        if msg.valide:
            self.derniere_cible = msg
            self.t_derniere_cible = self.get_clock().now().nanoseconds / 1e9

    def journal_periodique(self):
        if self.n_traitees:
            moy = (sum(self.durees_ms) / len(self.durees_ms)
                   if self.durees_ms else 0.0)
            self.get_logger().info(
                f"{self.n_images} img recues, {self.n_traitees} traitees | "
                f"main detectee {100.0 * self.n_mains / self.n_traitees:.0f} % | "
                f"inference {moy:.1f} ms | geste {self.geste_courant or '-'}")
        self.n_images = self.n_traitees = self.n_mains = 0

    # -- recadrage ---------------------------------------------------------

    def calculer_recadrage(self, largeur, hauteur):
        """Renvoie (x0, y0, x1, y1) ou None pour traiter l'image entiere."""
        cible = self.derniere_cible
        if cible is None or self.fx is None:
            return None

        maintenant = self.get_clock().now().nanoseconds / 1e9
        if maintenant - self.t_derniere_cible > self.timeout_cible:
            return None
        if cible.distance <= 0.0:
            return None

        largeur_buste = self.fx * LARGEUR_BUSTE_M / cible.distance
        cote = int(round(self.facteur_recadrage * largeur_buste))
        cote = max(96, min(cote, max(largeur, hauteur)))

        # Les mains se levent au-dessus du point d'ancrage, qui est le centre
        # du torse : on decale la vignette vers le haut.
        centre_x = cible.u
        centre_y = int(round(cible.v - self.decalage_haut * largeur_buste))

        x0 = max(0, centre_x - cote // 2)
        y0 = max(0, centre_y - cote // 2)
        x1 = min(largeur, x0 + cote)
        y1 = min(hauteur, y0 + cote)
        x0 = max(0, x1 - cote)
        y0 = max(0, y1 - cote)

        if x1 - x0 < 64 or y1 - y0 < 64:
            return None
        return (x0, y0, x1, y1)

    # -- traitement --------------------------------------------------------

    def sur_image(self, msg):
        self.n_images += 1

        # Limitation de cadence AVANT le decodage JPEG : une image ignoree ne
        # doit rien couter. C'est la principale economie du noeud.
        maintenant = time.monotonic()
        if maintenant - self._t_dernier_traitement < self.periode_traitement:
            return
        self._t_dernier_traitement = maintenant

        tampon = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(tampon, cv2.IMREAD_COLOR)
        if image is None:
            return

        hauteur, largeur = image.shape[:2]
        self.n_traitees += 1

        if self.fx is None:
            self.fx = fusion.focale_par_defaut(largeur)
            self.cx = largeur / 2.0

        boite = self.calculer_recadrage(largeur, hauteur)
        if boite is not None:
            x0, y0, x1, y1 = boite
            vignette = image[y0:y1, x0:x1]
        else:
            x0 = y0 = 0
            vignette = image

        # Agrandissement : MediaPipe Hands ne detecte rien sur une main de
        # trente pixels. L'interpolation cubique conserve mieux les contours
        # des doigts que l'interpolation lineaire.
        h_v, l_v = vignette.shape[:2]
        echelle = self.taille_traitement / max(h_v, l_v)
        if echelle > 1.0:
            vignette = cv2.resize(vignette, None, fx=echelle, fy=echelle,
                                  interpolation=cv2.INTER_CUBIC)
        else:
            echelle = 1.0

        t0 = time.perf_counter()

        if self.clahe is not None:
            lab = cv2.cvtColor(vignette, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            vignette = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
        resultats = self.mains.process(
            cv2.cvtColor(vignette, cv2.COLOR_BGR2RGB))
        self.durees_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(self.durees_ms) > 100:
            self.durees_ms.pop(0)

        reperes = None
        if resultats.multi_hand_landmarks:
            self.n_mains += 1
            # Avec plusieurs mains visibles, on retient la plus grande :
            # c'est celle de la personne suivie, les autres etant plus loin.
            reperes = max(resultats.multi_hand_landmarks,
                          key=self.envergure).landmark

        self.geste_courant, a_emettre, self.progression = \
            self.reconnaisseur.maj(reperes)

        if a_emettre != AUCUN:
            self.get_logger().info(f"Geste confirme : {a_emettre}")
            self.pub_geste.publish(String(data=a_emettre))

        if self.flux is not None:
            self.flux.publier(self.annoter(image, vignette, resultats,
                                           boite, (x0, y0), echelle))

    @staticmethod
    def envergure(main):
        """Diagonale de la boite englobante de la main, en coordonnees normalisees."""
        xs = [r.x for r in main.landmark]
        ys = [r.y for r in main.landmark]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    # -- affichage ---------------------------------------------------------

    def annoter(self, image, vignette, resultats, boite, origine, echelle):
        hauteur, largeur = image.shape[:2]

        if boite is not None:
            cv2.rectangle(image, (boite[0], boite[1]), (boite[2], boite[3]),
                          (120, 120, 200), 1)

        if resultats.multi_hand_landmarks:
            x0, y0 = origine
            for main in resultats.multi_hand_landmarks:
                points = []
                for r in main.landmark:
                    u = int(round(x0 + r.x * vignette.shape[1] / echelle))
                    v = int(round(y0 + r.y * vignette.shape[0] / echelle))
                    points.append((u, v))
                for a, b in mp.solutions.hands.HAND_CONNECTIONS:
                    cv2.line(image, points[a], points[b], (200, 200, 60), 1)
                for pt in points:
                    cv2.circle(image, pt, 2, (60, 220, 255), -1)

        bandeau = image.copy()
        cv2.rectangle(bandeau, (0, 0), (largeur, 44), (0, 0, 0), -1)
        cv2.addWeighted(bandeau, 0.55, image, 0.45, 0, image)

        couleur = COULEURS_GESTE.get(self.geste_courant, COULEURS_GESTE[AUCUN])
        libelle = self.geste_courant or "aucun geste"
        cv2.putText(image, libelle, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)
        if self.progression:
            cv2.putText(image, self.progression, (8, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        mode = "recadre" if boite is not None else "image entiere"
        cv2.putText(image, mode, (largeur - 110, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1)
        return image

    def destroy_node(self):
        self.mains.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    noeud = DetecteurGestes()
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
