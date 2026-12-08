"""
Base du code :
- constantes physiques
- classes de base (Atmosphere, Etage)
- implementation generale de Runge-Kutta d'ordre 4 
- configuration de la fusee a l'etat initial
"""

import numpy as np


kappa = 0.0034836177811575927  # [m**2/(K*s**2)]
h_0 = 0.0                        # altitude initiale [m]
T_0 = 288.15                     # temperature a la surface de la Terre [K]
rho_0 = 1.225                    # densite de l'air au niveau de la mer [kg/m**3]
R_0 = 6371000.0                  # rayon de la Terre [m]
g = 9.80665                      # acceleration gravifique [m/s**2]
L_B = 0.0065                     # gradient thermique vertical [K/m]
periode = 86164.0905         # duree d'un tour complet de la Terre [s]
omega = 2 * np.pi / periode  # vitesse angulaire de la Terre [rad/s]
GxM = g * (R_0 ** 2)       # donne par la formule de g = G*M/R_O**2 [m**3/s**2]

# Coordonnees de Kourou : 5°14'9.60" N, -52°46'30.00" W
KOUROU_LAT_DEG = 5 + 14 / 60 + 9.6 / 3600
KOUROU_LON_DEG = -(52 + 46 / 60 + 30 / 3600)
KOUROU_LAT_RAD = np.deg2rad(KOUROU_LAT_DEG)
KOUROU_LON_RAD = np.deg2rad(KOUROU_LON_DEG)
OMEGA_EFF = omega * np.cos(KOUROU_LAT_RAD)

TARGET_ALTITUDE = 400000.0              # altitude cible de l'orbite circulaire [m]
R_TARGET = R_0 + TARGET_ALTITUDE        # rayon orbital cible [m]
V_ORB_TARGET = float(np.sqrt(GxM / R_TARGET)) # vitesse minimale de mise en orbite [m/s]

OMEGA_VEC = np.array([0.0, 0.0, omega])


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
        """
        Retourne la densite de l'air rho [kg/m**3] a l'altitude h [m].
        """
        denom = T_0 - L_B * h
        if denom <= 0.0:
            return 0.0
        return float(rho_0 * ((T_0 / denom) ** self.exp))


class Etage:
    """
    Parametres d'un etage de la fusee.
    """

    def __init__(self, m_vide, m_fuel, P, C_a, C):
        self.m_vide = m_vide            # masse a vide de l'etage [kg]
        self.m_fuel = m_fuel            # masse de carburant embarquee [kg]
        self.poussee = P                # poussee fournie [N]
        self.C_a = C_a                  # coefficient aerodynamique [m**2]
        self.fuel_consumption = C       # debit de carburant [kg/s]

    def max_burn_time(self):
        """
        Temps maximal de combustion de tout le carburant de l'etage [s].
        """
        if self.fuel_consumption <= 0.0:
            return 0.0
        return self.m_fuel / self.fuel_consumption


def derivatives_rk_4(derivatives, x, y, h):
    """
    retourne les k_i pour RK4
    """
    k_1 = derivatives(x, y)
    k_2 = derivatives(x + h / 2, y + h / 2 * k_1)
    k_3 = derivatives(x + h / 2, y + h / 2 * k_2)
    k_4 = derivatives(x + h, y + h * k_3)
    return (k_1 + 2 * k_2 + 2 * k_3 + k_4) / 6

def rk_4(derivatives, x, y, x_max, h):
    """
    implementation de RK4 (d'après le cours)
    """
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

    # Vitesse initiale a cause de la rotation de la Terre : v = omega x r
    vel = np.cross(OMEGA_VEC, pos)
    return np.concatenate([pos, vel])


def configurer_fusee(utiliser_parametres_ajustes=True):
    """
    Cree et retourne les differents etages de la fusee :
    - utiliser_parametres_ajustes=False : valeurs proposees dans les consignes
    - utiliser_parametres_ajustes=True  : valeurs ajustees car celles proposees ne permettent pas a la fusee 
    d'atteindre l'orbite a 400km
    """
    if utiliser_parametres_ajustes:
        booster = Etage(m_vide=3500.0, m_fuel=40000.0, P=1000000.0, C_a=2.82, C=333.33)
        etage2 = Etage(m_vide=6500.0, m_fuel=105000.0, P=1500000.0, C_a=3.42, C=350.0)
        etage3 = Etage(m_vide=2250.0, m_fuel=25200.0, P=450000.0, C_a=2.78, C=147.0)
        module = Etage(m_vide=5500.0, m_fuel=0.0, P=0.0, C_a=2.86, C=0.0)
    else:
        booster = Etage(m_vide=3500.0, m_fuel=40000.0, P=1000000.0, C_a=2.82, C=333.33)
        etage2 = Etage(m_vide=6500.0, m_fuel=105000.0, P=1000000.0, C_a=3.42, C=350.0)
        etage3 = Etage(m_vide=2250.0, m_fuel=25200.0, P=300000.0, C_a=2.78, C=105.0)
        module = Etage(m_vide=7000.0, m_fuel=0.0, P=0.0, C_a=2.86, C=0.0)

    
    return booster, etage2, etage3, module

