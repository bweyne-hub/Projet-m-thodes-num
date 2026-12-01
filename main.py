import numpy as np
import matplotlib.pyplot as plt

# Constantes physiques
kappa = 0.0034836177811575927 #[m**2/(K*s**2)]
h_0 = 0 # altitude de depart [m]
T_0 = 288.15 # temperature a la surface de la terre [K/m]
rho_0 = 1.225 # densité de l'atmosphère au niveau de la mer, trouvee sur internet [kg/m**3]
R_0 = 6371000 # rayon de la terre [m]
g = 9.80665 # [m/s**2]
L_B = 0.0065 # [K/m]
sideral_day = 86164.0905 # durée d'un tour complet de la terre sur elle-meme, trouvé sur internet [s]
omega = 2 * np.pi / sideral_day # vitesse angulaire de la terre [rad/s]
GxM_earth = g * (R_0 ** 2) # G (const. grav. universelle) x masse de la terre, donnée par g = G*M/R**2, [m**3/s**2]

# Coordonnées de Kourou : 5°14'9.60" N, -52°46'30.00" W
KOUROU_LAT_DEG = 5 + 14 / 60 + 9.6 / 3600
KOUROU_LON_DEG = -(52 + 46 / 60 + 30 / 3600)
KOUROU_LAT_RAD = np.deg2rad(KOUROU_LAT_DEG)
KOUROU_LON_RAD = np.deg2rad(KOUROU_LON_DEG)
OMEGA_EFF = omega * np.cos(KOUROU_LAT_RAD)
TARGET_ALTITUDE = 400000                # Altitude cible de l'orbite circulaire [m]
R_TARGET = R_0 + TARGET_ALTITUDE       # Rayon orbital cible [m]
V_ORB_TARGET = float(np.sqrt(GxM_earth / R_TARGET))

class Atmosphere:
    """
    On utilise la formule proposee pour la densite de l'atmosphere terrestre:

    rho(h) = rho(0) * (T_0 / (T_0 - L_B * h))**(1 - g * kappa / L_B).
    
    Limite : rho(h) = 0 lorsque T_0 - L_B * h <= 0.
    """
    def __init__(self):
        self.exp = 1.0 - (g * kappa) / L_B
        self.h_limit = T_0 / L_B

    def density(self, h):
        """
        Retourne la densite de l'atmosphere [kg/m**3] a l'altitude h [m] par rapport au niveau de la mer h_0 = 0 [m].
        """
        denom = T_0 - L_B * h
        if denom <= 0.0:
            return 0.0
        return float(rho_0 * ((T_0 / denom) ** self.exp))
    
class Etage:
    """
    Parametres d'un etage/module de la fusee Soyouz.
    """
    def __init__(self, m_vide, m_fuel, P, C_a, C):
        self.m_vide = m_vide        # masse a vide de l'etage [kg]
        self.m_fuel = m_fuel        # masse de carburant embarquee [kg]
        self.thrusts = P            # poussee fournie [N]
        self.C_a = C_a              # coefficient aerodynamique [m**2]
        self.fuel_consumption = C   # consommation (debit) de carburant [kg/s]

    def max_burn_time(self):
        """
        Temps de combustion de tout le carburant d'un etage
        """
        return self.m_fuel / self.fuel_consumption


class Coordinates:
    """
    Coordonnees d'un objet dans le referentiel (r, theta, phi) 
    solidaire a la rotation de la terre
    dont l'origine est au centre de la terre.
    """
    def __init__(self, r, theta, phi):
        self.r = r                      # distance au centre de la terre [m]
        self.latitude = theta           # latitude [rad]
        self.longitude = phi            # longitude [rad]
        self.altitude = self.r - R_0    # altitude par rapport au niveau de la mer [m]

    def spheric2cartesian(self):
        """
        Passe des coordonnees spheriques (r, theta, phi) (GPS) aux coordonnees cartesiennes (x,y,z)
        On reste dans un referentiel tournant avec la terre
        """
        return self.r * np.cos(self.latitude) * np.cos(self.longitude), (-1) * self.r * np.cos(self.latitude) * np.sin(self.longitude), self.r * np.sin(self.latitude)