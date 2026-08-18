from setuptools import setup
import os
from glob import glob

package_name = 'suivi_personne'

setup(
    name=package_name,
    version='0.2.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Francesco Corvaglia',
    maintainer_email='francesco.corvaglia@etu.hesge.ch',
    description='Suivi autonome de personne sur ROSbot 2 Pro (travail de bachelor).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'detecteur_mediapipe = suivi_personne.detecteur_mediapipe:main',
            'detecteur_yolo = suivi_personne.detecteur_yolo:main',
            'controleur = suivi_personne.controleur:main',
            'detecteur_gestes = suivi_personne.detecteur_gestes:main',
        ],
    },
)
