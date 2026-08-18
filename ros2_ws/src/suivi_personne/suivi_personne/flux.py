#!/usr/bin/env python3
"""
Serveur de diffusion MJPEG pour la supervision des detecteurs.

Diffuse la derniere image annotee au format multipart/x-mixed-replace, lisible
directement par un navigateur sans client dedie.

Limitation de charge
--------------------
L'encodage JPEG d'une image 640x480 coute plusieurs millisecondes, et il
s'execute dans le meme processus Python que l'inference : a 30 Hz, sur deux
noeuds simultanes, il prend une part sensible du temps disponible. Or un flux
de supervision n'a aucun besoin de 30 Hz.

Deux garde-fous sont donc appliques a la source :
  - une cadence maximale (10 Hz par defaut), les images excedentaires etant
    simplement ignorees sans etre encodees ;
  - une reduction d'echelle optionnelle avant encodage.

Ces limites ne concernent que l'affichage : la boucle de perception et de
commande continue de tourner a pleine cadence.

Usage :
    flux = ServeurFlux(port=5000, hz_max=10.0, echelle=0.75)
    flux.demarrer()
    ...
    flux.publier(image_annotee)
"""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class ServeurFlux:

    def __init__(self, port=5000, qualite=65, hz_max=10.0, echelle=1.0):
        self.port = port
        self.qualite = qualite
        self.periode_min = 1.0 / hz_max if hz_max > 0 else 0.0
        self.echelle = echelle

        self._image = None
        self._verrou = threading.Lock()
        self._evenement = threading.Event()
        self._serveur = None
        self._dernier = 0.0
        self.n_ignorees = 0

    def publier(self, image):
        """Remplace l'image diffusee, en respectant la cadence maximale.

        Renvoie True si l'image a ete retenue. Les images ignorees ne sont ni
        copiees ni encodees : c'est la ou se fait l'economie.
        """
        maintenant = time.monotonic()
        if maintenant - self._dernier < self.periode_min:
            self.n_ignorees += 1
            return False
        self._dernier = maintenant

        if self.echelle != 1.0:
            image = cv2.resize(image, None,
                               fx=self.echelle, fy=self.echelle,
                               interpolation=cv2.INTER_AREA)

        with self._verrou:
            self._image = image
        self._evenement.set()
        return True

    def _lire(self):
        with self._verrou:
            return None if self._image is None else self._image.copy()

    def demarrer(self):
        """Lance le serveur dans un thread demon et renvoie son URL."""
        parent = self

        class Gestionnaire(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header(
                    "Content-type",
                    "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                while True:
                    parent._evenement.wait(timeout=2.0)
                    parent._evenement.clear()
                    image = parent._lire()
                    if image is None:
                        continue
                    ok, jpg = cv2.imencode(
                        ".jpg", image,
                        [cv2.IMWRITE_JPEG_QUALITY, parent.qualite])
                    if not ok:
                        continue
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpg.tobytes())
                        self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        break

            def log_message(self, *args):
                pass  # silence les logs HTTP

        self._serveur = ThreadingHTTPServer(("0.0.0.0", self.port), Gestionnaire)
        threading.Thread(target=self._serveur.serve_forever,
                         daemon=True).start()
        return f"http://localhost:{self.port}"
