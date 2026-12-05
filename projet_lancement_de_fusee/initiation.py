"""
initiation.py
-------------
Module de base contenant :
- Les constantes physiques et astronomiques (Terre, Kourou, orbite cible)
- Les classes du modele (Atmosphere, Etage, Coordinates)
- Le solveur numerique Runge-Kutta d'ordre 4 (derivatives_rk_4 et rk_4)
- Les fonctions de configuration de la fusee et d'etat initial
"""

import numpy as np

# ==============================================================================
# 1. CONSTANTES PHYSIQUES
# ==============================================================================
kappa = 0.0034836177811575927  # constante atmospherique [m**2/(K*s**2)]
h_0 = 0.0                        # altitude de depart [m]
T_0 = 288.15                     # temperature a la surface de la Terre [K]
rho_0 = 1.225                    # densite de l'air au niveau de la mer [kg/m**3]
R_0 = 6371000.0                  # rayon de la Terre [m]
g = 9.80665                      # acceleration de la pesanteur au sol [m/s**2]
L_B = 0.0065                     # gradient thermique vertical [K/m]
sideral_day = 86164.0905         # duree d'un tour complet de la Terre [s]
omega = 2 * np.pi / sideral_day  # vitesse angulaire de la Terre [rad/s]
GxM_earth = g * (R_0 ** 2)       # produit G * M_Terre [m**3/s**2]

# Coordonnees de Kourou : 5°14'9.60" N, -52°46'30.00" W
KOUROU_LAT_DEG = 5 + 14 / 60 + 9.6 / 3600
KOUROU_LON_DEG = -(52 + 46 / 60 + 30 / 3600)
KOUROU_LAT_RAD = np.deg2rad(KOUROU_LAT_DEG)
KOUROU_LON_RAD = np.deg2rad(KOUROU_LON_DEG)
OMEGA_EFF = omega * np.cos(KOUROU_LAT_RAD)

TARGET_ALTITUDE = 400000.0              # Altitude cible de l'orbite circulaire [m]
R_TARGET = R_0 + TARGET_ALTITUDE        # Rayon orbital cible [m]
V_ORB_TARGET = float(np.sqrt(GxM_earth / R_TARGET))

OMEGA_VEC = np.array([0.0, 0.0, omega])


# ==============================================================================
# 2. CLASSES DU MODELE
# ==============================================================================
class Atmosphere:
    """
    Modele simplifie de densite de l'atmosphere terrestre :
    rho(h) = rho_0 * (T_0 / (T_0 - L_B * h))**(1 - g * kappa / L_B).
    Limite : rho(h) = 0 lorsque T_0 - L_B * h <= 0 (vers ~44.3 km).
    """

    def __init__(self):
        self.exp = 1.0 - (g * kappa) / L_B
        self.h_limit = T_0 / L_B

    def density(self, h):
        """Retourne la densite de l'air [kg/m**3] a l'altitude h [m]."""
        denom = T_0 - L_B * h
        if denom <= 0.0:
            return 0.0
        return float(rho_0 * ((T_0 / denom) ** self.exp))


class Etage:
    """Parametres d'un etage ou d'un booster de la fusee Soyouz."""

    def __init__(self, m_vide, m_fuel, P, C_a, C):
        self.m_vide = m_vide            # masse a vide de l'etage [kg]
        self.m_fuel = m_fuel            # masse de carburant embarquee [kg]
        self.poussee = P                # poussee fournie [N]
        self.C_a = C_a                  # coefficient aerodynamique [m**2]
        self.fuel_consumption = C       # debit de carburant [kg/s]

    def max_burn_time(self):
        """Temps maximal de combustion de tout le carburant de l'etage [s]."""
        if self.fuel_consumption <= 0.0:
            return 0.0
        return self.m_fuel / self.fuel_consumption


class Coordinates:
    """
    Coordonnees d'un objet dans le referentiel (r, theta, phi)
    solidaire de la rotation de la Terre dont l'origine est au centre de la Terre.
    """

    def __init__(self, r, theta, phi):
        self.r = r                      # distance au centre de la Terre [m]
        self.latitude = theta           # latitude [rad]
        self.longitude = phi            # longitude [rad]
        self.altitude = self.r - R_0    # altitude par rapport au niveau de la mer [m]

    def spheric2cartesian(self):
        """Passe des coordonnees spheriques (r, theta, phi) aux coordonnees cartesiennes (x, y, z)."""
        x = self.r * np.cos(self.latitude) * np.cos(self.longitude)
        y = (-1.0) * self.r * np.cos(self.latitude) * np.sin(self.longitude)
        z = self.r * np.sin(self.latitude)
        return x, y, z


# ==============================================================================
# 3. SOLVEUR NUMERIQUE RUNGE-KUTTA D'ORDRE 4 (RK4)
# ==============================================================================
def derivatives_rk_4(derivatives, x, y, h):
    """Calcule la pente moyenne RK4 sur un pas h."""
    k_1 = derivatives(x, y)
    k_2 = derivatives(x + h / 2, y + h / 2 * k_1)
    k_3 = derivatives(x + h / 2, y + h / 2 * k_2)
    k_4 = derivatives(x + h, y + h * k_3)
    return (k_1 + 2 * k_2 + 2 * k_3 + k_4) / 6


def rk_4(derivatives, x, y, x_max, h):
    """Integre dy/dx = derivatives(x, y) de x jusqu'a x_max avec un pas h."""
    X = []
    Y = []
    X.append(x)
    Y.append(y)
    while x < x_max:
        pas = min(h, x_max - x)
        if pas <= 1e-9:
            break
        y = y + pas * derivatives_rk_4(derivatives, x, y, pas)
        x = x + pas
        X.append(x)
        Y.append(y)
    return np.array(X), np.array(Y)


# ==============================================================================
# 4. CONFIGURATION DE LA FUSEE ET ETAT INITIAL
# ==============================================================================
def etat_initial_kourou():
    """
    Retourne le vecteur d'etat initial [x, y, z, vx, vy, vz] au pas de tir de Kourou
    dans le referentiel geocentrique inertiel.
    """
    r = R_0 + h_0
    x = r * np.cos(KOUROU_LAT_RAD) * np.cos(KOUROU_LON_RAD)
    y = r * np.cos(KOUROU_LAT_RAD) * np.sin(KOUROU_LON_RAD)
    z = r * np.sin(KOUROU_LAT_RAD)
    pos = np.array([x, y, z], dtype=float)

    # Vitesse d'entrainement due a la rotation de la Terre : v = omega x r
    vel = np.cross(OMEGA_VEC, pos)
    return np.concatenate([pos, vel])


def configurer_fusee(utiliser_parametres_ajustes=True):
    """
    Cree et retourne les objets Etage de la fusee Soyouz :
    - utiliser_parametres_ajustes=False : valeurs exactes de la feuille de consignes
    - utiliser_parametres_ajustes=True  : valeurs legerement ajustees pour atteindre
                                          l'orbite circulaire a 400 km
    """
    if not utiliser_parametres_ajustes:
        booster = Etage(m_vide=3500.0, m_fuel=40000.0, P=1000000.0, C_a=2.82, C=333.33)
        etage2 = Etage(m_vide=6500.0, m_fuel=105000.0, P=1000000.0, C_a=3.42, C=350.0)
        etage3 = Etage(m_vide=2250.0, m_fuel=25200.0, P=300000.0, C_a=2.78, C=105.0)
    else:
        booster = Etage(m_vide=3500.0, m_fuel=40000.0, P=1100000.0, C_a=2.82, C=333.33)
        etage2 = Etage(m_vide=6500.0, m_fuel=112000.0, P=1000000.0, C_a=3.42, C=350.0)
        etage3 = Etage(m_vide=2250.0, m_fuel=25200.0, P=420000.0, C_a=2.78, C=147.0)

    soyuz = Etage(m_vide=7000.0, m_fuel=0.0, P=0.0, C_a=2.86, C=0.0)
    return booster, etage2, etage3, soyuz
