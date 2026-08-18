# Cible detectee par un noeud de perception.
#
# Interface commune a toutes les approches de detection (MediaPipe, ArUco,
# couleur, YOLO...). Le controleur ne connait que ce message : changer de
# detecteur ne demande aucune modification de la commande, et deux approches
# peuvent etre comparees sur une base strictement identique.

std_msgs/Header header

bool    valide          # false = aucune cible exploitable dans cette image
float32 azimut          # rad, positif vers la gauche du robot
float32 distance        # m, -1.0 si aucune distance fiable disponible
float32 confiance       # 0.0 a 1.0
int32   u               # abscisse du point d'ancrage dans l'image (px)
int32   v               # ordonnee du point d'ancrage dans l'image (px)
uint16  largeur_image   # px
uint16  hauteur_image   # px
string  source          # "mediapipe", "aruco", "couleur", ...
