#!/usr/bin/env python3
"""Lance la chaine complete de suivi : detecteur + controleur.

Le mode par defaut est INACTIF : le controleur calcule et publie des
commandes nulles. Cela permet de verifier toute la chaine, flux MJPEG
compris, sans que le robot bouge. Passer actif:=true pour le liberer.

Exemples :
    ros2 launch suivi_personne suivi.launch.py
    ros2 launch suivi_personne suivi.launch.py actif:=true
    ros2 launch suivi_personne suivi.launch.py actif:=true distance_cible:=1.5
    ros2 launch suivi_personne suivi.launch.py complexite:=1 v_max:=0.2
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arguments = [
        DeclareLaunchArgument(
            "actif", default_value="false",
            description="true pour envoyer reellement les commandes au robot"),
        DeclareLaunchArgument(
            "complexite", default_value="0",
            description="model_complexity MediaPipe : 0 lite, 1 full, 2 heavy"),
        DeclareLaunchArgument(
            "distance_cible", default_value="1.20",
            description="distance de suivi souhaitee, en metres"),
        DeclareLaunchArgument(
            "zone_morte", default_value="0.25",
            description="tolerance autour de la consigne, en metres"),
        DeclareLaunchArgument(
            "v_max", default_value="0.35",
            description="vitesse lineaire maximale, en m/s"),
        DeclareLaunchArgument(
            "w_max", default_value="0.80",
            description="vitesse angulaire maximale, en rad/s"),
        DeclareLaunchArgument(
            "port_flux", default_value="5000",
            description="port HTTP du flux MJPEG de supervision"),
        DeclareLaunchArgument(
            "flux_actif", default_value="true",
            description="false pour desactiver le flux et gagner du CPU"),
    ]

    detecteur = Node(
        package="suivi_personne",
        executable="detecteur_mediapipe",
        name="detecteur_mediapipe",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "complexite": LaunchConfiguration("complexite"),
            "port_flux": LaunchConfiguration("port_flux"),
            "flux_actif": LaunchConfiguration("flux_actif"),
        }],
    )

    controleur = Node(
        package="suivi_personne",
        executable="controleur",
        name="controleur",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "actif": LaunchConfiguration("actif"),
            "distance_cible_m": LaunchConfiguration("distance_cible"),
            "zone_morte_m": LaunchConfiguration("zone_morte"),
            "v_max": LaunchConfiguration("v_max"),
            "w_max": LaunchConfiguration("w_max"),
        }],
    )

    return LaunchDescription(arguments + [detecteur, controleur])
