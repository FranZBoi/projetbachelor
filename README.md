# Système de suivi autonome pour robot mobile

Travail de bachelor - HEPIA - Francesco Corvaglia - 2026

📄 **[Mémoire (PDF)](docs/memoire_bachelor_corvaglia_2026.pdf)**

Suivi autonome d'une personne par un robot Husarion ROSbot 2 Pro, sans
équipement porté par la cible. La détection repose sur YOLO et le suivi
d'identité sur ByteTrack, l'estimation de distance sur la fusion entre la
vision et le LiDAR. Une commande gestuelle permet de suspendre et de
reprendre le suivi.

Le traitement est déporté sur un PC relié au robot par le
réseau, l'ordinateur embarqué ne disposant pas de la puissance nécessaire.

## Organisation

| Répertoire | Contenu |
|---|---|
| `ros2_ws/src/suivi_msgs` | Définition du message de cible |
| `ros2_ws/src/suivi_personne` | Nœuds de détection, de gestes et de commande |
| `outils` | Scripts d'analyse hors ligne des enregistrements |
| `docker` | Construction des deux environnements logiciels |
| `configRobot` | Configuration relevée sur le robot |
| `resultats` | Relevés chiffrés des mesures présentées dans le mémoire |
| `docs` | Mémoire du travail de bachelor |

Les enregistrements de capteurs ne figurent pas sur ce dépôt en raison de leur volume. Leurs conditions de réalisation sont décrites dans l'annexe 5 du [mémoire](docs/memoire_bachelor_corvaglia_2026.pdf).

## Mise en œuvre

Voir les annexes 2 et 3 du [mémoire](docs/memoire_bachelor_corvaglia_2026.pdf) pour la procédure complète.

```bash
docker build -t bachelor-mediapipe -f docker/Dockerfile.mediapipe .
docker build -t bachelor-yolo -f docker/Dockerfile.yolo .

./lancer_yolo.sh
colcon build --symlink-install
source install/setup.bash
ros2 launch suivi_personne suivi_yolo.launch.py
```