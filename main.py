import numpy as np
import matplotlib.pyplot as plt

# Constantes physiques
kappa = 0.0034836177811575927 # [m**2/(K*s**2)]
h_0 = 0                         # altitude de depart [m]
T_0 = 288.15                    # temperature a la surface de la terre [K/m]
rho_0 = 1.225                   # densité de l'atmosphère au niveau de la mer, trouvee sur internet [kg/m**3]
R_0 = 6371000                   # rayon de la terre [m]
g = 9.80665                     # [m/s**2]
L_B = 0.0065                    # [K/m]
period = 86164.0905             # période de rotation de la terre, trouvé sur internet [s]
omega = 2 * np.pi / period      # norme vitesse angulaire de la terre [rad/s]
omega_vec = np.array([0.0, 0.0, omega]) # vecteur vitesse de rotation de la terre
GxM_earth = g * (R_0 ** 2)      # G (const. grav. universelle) x masse de la terre, donnée par g = G*M/R**2, [m**3/s**2]

# Coordonnées de Kourou : 5°14'9.60" N, -52°46'30.00" W
kourou_lat_deg = 5 + 14 / 60 + 9.6 / 3600
kourou_lon_deg = -(52 + 46 / 60 + 30 / 3600)
kourou_lat_rad = np.deg2rad(kourou_lat_deg)
kourou_lon_rad = np.deg2rad(kourou_lon_deg)

target_altitude = 400000                # altitude cible de l'orbite circulaire [m]
R_target = R_0 + target_altitude       # rayon orbital cible [m]
v_orb_target = float(np.sqrt(GxM_earth / R_target)) # vitesse minimale de mise en orbite [m/s]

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


def etat_initial():
    """
    Retourne le vecteur d'etat initial [x, y, z, vx, vy, vz] a Kourou.
    """
    r = R_0 + h_0
    x = r * np.cos(kourou_lat_rad) * np.cos(kourou_lon_rad)
    y = r * np.cos(kourou_lat_rad) * np.sin(kourou_lon_rad)
    z = r * np.sin(kourou_lat_rad)
    pos = np.array([x, y, z], dtype=float)

    # Vitesse due a la rotation de la Terre : v = omega x r
    vel = np.cross(omega_vec, pos)
    return np.concatenate([pos, vel])

def calculer_acceleration(pos, vel, masse_tot, ca_tot, poussee_vec, atmo):
    """
    Calcule l'acceleration totale dans le referentiel geocentrique inertiel.
    """
    r = np.linalg.norm(pos)
    h = r - R_0

    # Gravite
    a_grav = -(GxM_earth / (r ** 3)) * pos

    # Frottements de l'air (avec rotation de la Terre)
    v_air = np.cross(omega_vec, pos) 
    v_rel = vel - v_air                 # vitesse relative de la fusée par rappor à l'air
    v_rel_norm = np.linalg.norm(v_rel)
    rho = atmo.density(h)

    if rho > 0.0 and v_rel_norm > 0.0:
        a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / masse_tot
    else:
        a_aero = np.zeros(3)

    # Poussee
    a_poussee = poussee_vec / masse_tot

    return a_grav + a_aero + a_poussee


def pas_rk_4(etat, dt, masse_tot, ca_tot, poussee_vec, atmo):
    """Avance d'un pas de temps dt avec la methode de Runge-Kutta d'ordre 4."""
    pos = etat[:3]
    vel = etat[3:]

    k1_r = vel
    k1_v = calculer_acceleration(pos, vel, masse_tot, ca_tot, poussee_vec, atmo)

    k2_r = vel + 0.5 * dt * k1_v
    k2_v = calculer_acceleration(pos + 0.5 * dt * k1_r, k2_r, masse_tot, ca_tot, poussee_vec, atmo)

    k3_r = vel + 0.5 * dt * k2_v
    k3_v = calculer_acceleration(pos + 0.5 * dt * k2_r, k3_r, masse_tot, ca_tot, poussee_vec, atmo)

    k4_r = vel + dt * k3_v
    k4_v = calculer_acceleration(pos + dt * k3_r, k4_r, masse_tot, ca_tot, poussee_vec, atmo)

    pos_suiv = pos + (dt / 6.0) * (k1_r + 2 * k2_r + 2 * k3_r + k4_r)
    vel_suiv = vel + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

    return np.concatenate([pos_suiv, vel_suiv])