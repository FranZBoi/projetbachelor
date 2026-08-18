#!/usr/bin/env python3
"""Chaine de suivi complete avec detection YOLO + ByteTrack.

Mode INACTIF par defaut : le controleur calcule et publie des commandes
nulles, ce qui permet de verifier toute la chaine sans que le robot bouge.

Exemples :
    ros2 launch suivi_personne suivi_yolo.launch.py
    ros2 launch suivi_personne suivi_yolo.launch.py actif:=true
    ros2 launch suivi_personne suivi_yolo.launch.py imgsz:=640
    ros2 launch suivi_personne suivi_yolo.launch.py \
        modele:=/opt/modeles/yolov8n_openvino_model device:=intel:gpu
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arguments = [
        DeclareLaunchArgument("actif", default_value="false"),
        DeclareLaunchArgument("modele", default_value="/opt/modeles/yolov8n.pt"),
        DeclareLaunchArgument("device", default_value="cpu"),
        DeclareLaunchArgument("imgsz", default_value="320"),
        DeclareLaunchArgument("seuil_conf", default_value="0.5"),
        DeclareLaunchArgument("tracker", default_value="bytetrack.yaml"),
        DeclareLaunchArgument("distance_cible", default_value="0.70"),
        DeclareLaunchArgument("v_max", default_value="0.35"),
        DeclareLaunchArgument("w_max", default_value="0.80"),
        DeclareLaunchArgument("port_flux", default_value="5000"),
        DeclareLaunchArgument("flux_actif", default_value="true"),
    ]

    detecteur = Node(
        package="suivi_personne",
        executable="detecteur_yolo",
        name="detecteur_yolo",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "modele": LaunchConfiguration("modele"),
            "device": LaunchConfiguration("device"),
            "imgsz": LaunchConfiguration("imgsz"),
            "seuil_conf": LaunchConfiguration("seuil_conf"),
            "tracker": LaunchConfiguration("tracker"),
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
            "v_max": LaunchConfiguration("v_max"),
            "w_max": LaunchConfiguration("w_max"),
        }],
    )

    return LaunchDescription(arguments + [detecteur, controleur])
