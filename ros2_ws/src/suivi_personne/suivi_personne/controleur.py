#!/usr/bin/env python3
"""
Noeud de commande du suivi.

Responsabilite unique : transformer un flux de messages Cible en commandes
de vitesse. Il ignore totalement la maniere dont la cible a ete detectee,
ce qui permet de comparer plusieurs detecteurs sans rien changer ici.

Quatre apports par rapport au prototype ArUco du projet de semestre :

  - Regulation de distance. Le prototype avancait a vitesse constante sans
    tenir compte de l'eloignement reel, et pouvait donc percuter une cible
    qui s'arrete. La vitesse est ici proportionnelle a l'ecart de distance,
    avec une zone morte.

  - Lissage des commandes. Une rampe limite l'acceleration lineaire et
    angulaire, ce qui attenue les oscillations observees a vitesse elevee.

  - Chien de garde. En architecture deportee, une coupure Wi-Fi laisserait
    le robot poursuivre sa derniere commande. Sans message Cible recent,
    le controleur envoie une commande nulle en continu.

  - Commande gestuelle. Un geste de la main met le suivi en pause ou le
    relance, sans telecommande ni interface.

Machine d'etats :
    SUIVI      cible visible : orientation et regulation de distance
    ATTENTE    cible perdue depuis peu : arret, on la suppose de retour
    RECHERCHE  cible perdue durablement : rotation sur place vers la
               derniere direction connue
    PAUSE      suivi suspendu par un geste, jusqu'a nouvel ordre
    ARRET      chien de garde declenche
"""

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from suivi_msgs.msg import Cible


def borner(valeur, minimum, maximum):
    return max(minimum, min(maximum, valeur))


class Controleur(Node):

    def __init__(self):
        super().__init__("controleur")

        # -- consignes -----------------------------------------------------
        self.declare_parameter("distance_cible_m", 0.70)
        self.declare_parameter("zone_morte_m", 0.25)
        self.declare_parameter("distance_secu_m", 0.40)

        # -- gains ---------------------------------------------------------
        self.declare_parameter("kp_lineaire", 0.50)
        self.declare_parameter("kp_angulaire", 1.20)
        self.declare_parameter("tolerance_angulaire_deg", 4.0)

        # -- limites --------------------------------------------------------
        self.declare_parameter("v_max", 0.60)
        self.declare_parameter("v_max_arriere", 0.15)
        self.declare_parameter("w_max", 0.80)
        self.declare_parameter("w_recherche", 0.45)
        self.declare_parameter("accel_lineaire", 1.00)
        self.declare_parameter("accel_angulaire", 2.50)
        self.declare_parameter("azimut_frein_deg", 70.0)

        # -- temporisations -------------------------------------------------
        self.declare_parameter("frequence_hz", 20.0)
        self.declare_parameter("timeout_cible_s", 0.40)
        self.declare_parameter("delai_recherche_s", 0.70)

        # -- modes -----------------------------------------------------------
        self.declare_parameter("actif", True)
        self.declare_parameter("gestes_actifs", True)

        # Le raccourci p n'est valable qu'une fois TOUS les parametres
        # declares : ROS 2 refuse de lire un parametre non declare.
        p = self.get_parameter
        self.distance_cible = p("distance_cible_m").value
        self.zone_morte = p("zone_morte_m").value
        self.distance_secu = p("distance_secu_m").value
        self.kp_lin = p("kp_lineaire").value
        self.kp_ang = p("kp_angulaire").value
        self.tol_ang = math.radians(p("tolerance_angulaire_deg").value)
        self.v_max = p("v_max").value
        self.v_max_arriere = p("v_max_arriere").value
        self.w_max = p("w_max").value
        self.w_recherche = p("w_recherche").value
        self.accel_lin = p("accel_lineaire").value
        self.accel_ang = p("accel_angulaire").value
        self.azimut_frein = math.radians(p("azimut_frein_deg").value)
        self.timeout_cible = p("timeout_cible_s").value
        self.delai_recherche = p("delai_recherche_s").value
        self.actif = p("actif").value
        self.gestes_actifs = p("gestes_actifs").value

        self.periode = 1.0 / p("frequence_hz").value

        # -- etat interne ----------------------------------------------------
        self.derniere_cible = None
        self.t_derniere_cible = None
        self.t_derniere_validite = None
        self.derniere_direction = 1.0
        self.v_courante = 0.0
        self.w_courante = 0.0
        self.etat = "ATTENTE"
        self.suivi_autorise = True

        # -- entrees / sorties ------------------------------------------------
        self.create_subscription(Cible, "/cible", self.sur_cible, 10)
        self.create_subscription(String, "/geste", self.sur_geste, 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_etat = self.create_publisher(String, "/suivi/etat", 10)

        self.create_timer(self.periode, self.boucle)

        if not self.actif:
            self.get_logger().warn(
                "Demarre en mode inactif : aucune commande ne sera envoyee. "
                "Passer actif=true pour piloter le robot.")
        self.get_logger().info(
            f"Controleur demarre. Consigne {self.distance_cible:.2f} m "
            f"(zone morte +/-{self.zone_morte:.2f} m), "
            f"gestes {'actifs' if self.gestes_actifs else 'ignores'}.")

    # -- entrees -----------------------------------------------------------

    def sur_cible(self, msg):
        maintenant = self.get_clock().now().nanoseconds / 1e9
        self.derniere_cible = msg
        self.t_derniere_cible = maintenant
        if msg.valide:
            self.t_derniere_validite = maintenant
            # Memorise de quel cote la cible a disparu, pour orienter la
            # rotation de recherche du bon cote plutot qu'au hasard.
            if abs(msg.azimut) > self.tol_ang:
                self.derniere_direction = 1.0 if msg.azimut > 0 else -1.0

    def sur_geste(self, msg):
        """Un geste confirme met le suivi en pause ou le relance.

        Semantique de bascule : PAUME arrete jusqu'a nouvel ordre, POINTAGE
        relance. Deux gestes distincts pour deux etats, plutot qu'un geste
        unique dont l'effet dependrait de l'etat courant : l'utilisateur sait
        toujours ce qu'il commande, meme s'il a perdu le fil.
        """
        if not self.gestes_actifs:
            return
        if msg.data == "STOP" and self.suivi_autorise:
            self.suivi_autorise = False
            self.get_logger().info("Geste PAUME : suivi en pause.")
        elif msg.data == "SUIVRE" and not self.suivi_autorise:
            self.suivi_autorise = True
            self.get_logger().info("Geste POINTAGE : reprise du suivi.")

    # -- boucle de commande ------------------------------------------------

    def boucle(self):
        maintenant = self.get_clock().now().nanoseconds / 1e9
        v_voulue = 0.0
        w_voulue = 0.0

        # Chien de garde : plus aucun message recu du detecteur. Arret
        # immediat, sans rampe : si le lien est coupe, on ne temporise pas.
        if (self.t_derniere_cible is None
                or maintenant - self.t_derniere_cible > self.timeout_cible):
            self.etat = "ARRET"
            self.appliquer(0.0, 0.0, immediat=True)
            return

        # Pause demandee par geste. Placee apres le chien de garde pour que
        # celui-ci reste prioritaire, et avant toute logique de suivi.
        if not self.suivi_autorise:
            self.etat = "PAUSE"
            self.appliquer(0.0, 0.0)
            return

        cible = self.derniere_cible
        perdue_depuis = (maintenant - self.t_derniere_validite
                         if self.t_derniere_validite is not None else 1e9)

        if cible.valide:
            self.etat = "SUIVI"
            w_voulue = self.commande_angulaire(cible.azimut)
            v_voulue = self.commande_lineaire(cible.distance, cible.azimut)
        elif perdue_depuis < self.delai_recherche:
            # Perte breve : souvent une image ratee plutot qu'une vraie
            # disparition. On s'arrete sans tourner, la cible revient
            # generalement d'elle-meme.
            self.etat = "ATTENTE"
        else:
            self.etat = "RECHERCHE"
            w_voulue = self.w_recherche * self.derniere_direction

        self.appliquer(v_voulue, w_voulue)

    def commande_angulaire(self, azimut):
        if abs(azimut) < self.tol_ang:
            return 0.0
        return borner(self.kp_ang * azimut, -self.w_max, self.w_max)

    def commande_lineaire(self, distance, azimut):
        # Sans distance fiable, on se contente de rester oriente vers la
        # cible : avancer a l'aveugle serait le defaut du prototype initial.
        if distance <= 0.0:
            return 0.0

        if distance < self.distance_secu:
            return -self.v_max_arriere

        erreur = distance - self.distance_cible
        if abs(erreur) < self.zone_morte:
            return 0.0

        # On retire la zone morte pour eviter un saut de vitesse a la sortie
        # de celle-ci : la commande repart de zero et croit continument.
        erreur -= math.copysign(self.zone_morte, erreur)
        v = borner(self.kp_lin * erreur, -self.v_max_arriere, self.v_max)

        # Freinage en virage : avancer vite pendant une forte correction
        # angulaire produit des trajectoires en lacet.
        facteur = max(0.0, 1.0 - abs(azimut) / self.azimut_frein)
        return v * facteur if v > 0 else v

    def appliquer(self, v_voulue, w_voulue, immediat=False):
        """Rampe d'acceleration puis publication."""
        if immediat:
            self.v_courante = v_voulue
            self.w_courante = w_voulue
        else:
            dv_max = self.accel_lin * self.periode
            dw_max = self.accel_ang * self.periode
            self.v_courante += borner(v_voulue - self.v_courante,
                                      -dv_max, dv_max)
            self.w_courante += borner(w_voulue - self.w_courante,
                                      -dw_max, dw_max)

        cmd = Twist()
        if self.actif:
            cmd.linear.x = float(self.v_courante)
            cmd.angular.z = float(self.w_courante)
        self.pub_cmd.publish(cmd)

        etat = String()
        etat.data = self.etat
        self.pub_etat.publish(etat)


def main(args=None):
    rclpy.init(args=args)
    noeud = Controleur()
    try:
        rclpy.spin(noeud)
    except KeyboardInterrupt:
        pass
    finally:
        # Filet de securite : ne jamais laisser le robot sur une commande
        # non nulle en quittant.
        try:
            noeud.pub_cmd.publish(Twist())
        except Exception:
            pass
        noeud.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()