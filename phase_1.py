import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CONSTANTES PHYSIQUES (ton code initial)
# ==========================================
kappa = 0.0034836177811575927  # [m**2/(K*s**2)]
h_0 = 0.0                        # altitude de depart [m]
T_0 = 288.15                     # temperature a la surface de la terre [K]
rho_0 = 1.225                    # densite de l'atmosphere au niveau de la mer [kg/m**3]
R_0 = 6371000.0                  # rayon de la terre [m]
g = 9.80665                      # [m/s**2]
L_B = 0.0065                     # [K/m]
sideral_day = 86164.0905         # duree d'un tour complet de la terre [s]
omega = 2 * np.pi / sideral_day  # vitesse angulaire de la terre [rad/s]
GxM_earth = g * (R_0 ** 2)       # G * M_terre [m**3/s**2]

# Coordonnees de Kourou : 5°14'9.60" N, -52°46'30.00" W
KOUROU_LAT_DEG = 5 + 14 / 60 + 9.6 / 3600
KOUROU_LON_DEG = -(52 + 46 / 60 + 30 / 3600)
KOUROU_LAT_RAD = np.deg2rad(KOUROU_LAT_DEG)
KOUROU_LON_RAD = np.deg2rad(KOUROU_LON_DEG)

TARGET_ALTITUDE = 400000.0              # Altitude cible [m]
R_TARGET = R_0 + TARGET_ALTITUDE        # Rayon orbital cible [m]
V_ORB_TARGET = float(np.sqrt(GxM_earth / R_TARGET))

OMEGA_VEC = np.array([0.0, 0.0, omega])


# ==========================================
# 2. CLASSES DU MODELE
# ==========================================
class Atmosphere:
    def __init__(self):
        self.exp = 1.0 - (g * kappa) / L_B
        self.h_limit = T_0 / L_B

    def density(self, h):
        denom = T_0 - L_B * h
        if denom <= 0.0:
            return 0.0
        return float(rho_0 * ((T_0 / denom) ** self.exp))


class Etage:
    def __init__(self, m_vide, m_fuel, P, C_a, C):
        self.m_vide = m_vide            # masse a vide [kg]
        self.m_fuel = m_fuel            # masse de carburant [kg]
        self.poussee = P                # poussee [N]
        self.C_a = C_a                  # coefficient aerodynamique [m**2]
        self.fuel_consumption = C       # debit de carburant [kg/s]

    def max_burn_time(self):
        return self.m_fuel / self.fuel_consumption


# ==========================================
# 3. FONCTIONS DE SIMULATION (RK4)
# ==========================================
def etat_initial():
    """Retourne le vecteur d'etat initial [x, y, z, vx, vy, vz] a Kourou."""
    r = R_0 + h_0
    x = r * np.cos(KOUROU_LAT_RAD) * np.cos(KOUROU_LON_RAD)
    y = r * np.cos(KOUROU_LAT_RAD) * np.sin(KOUROU_LON_RAD)
    z = r * np.sin(KOUROU_LAT_RAD)
    pos = np.array([x, y, z], dtype=float)

    # Vitesse due a la rotation de la Terre : v = omega x r
    vel = np.cross(OMEGA_VEC, pos)
    return np.concatenate([pos, vel])


def calculer_acceleration(pos, vel, masse_tot, ca_tot, poussee_vec, atmo):
    """Calcule l'acceleration totale dans le referentiel geocentrique inertiel."""
    r = np.linalg.norm(pos)
    h = r - R_0

    # 1. Gravite
    a_grav = -(GxM_earth / (r ** 3)) * pos

    # 2. Frottements de l'air (l'air tourne avec la Terre)
    v_air = np.cross(OMEGA_VEC, pos)
    v_rel = vel - v_air
    v_rel_norm = np.linalg.norm(v_rel)
    rho = atmo.density(h)

    if rho > 0.0 and v_rel_norm > 0.0:
        a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / masse_tot
    else:
        a_aero = np.zeros(3)

    # 3. Poussee
    a_poussee = poussee_vec / masse_tot

    return a_grav + a_aero + a_poussee


def pas_rk4(etat, dt, masse_tot, ca_tot, poussee_vec, atmo):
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


def simuler_phase1(duree_poussee, dt=0.5, t_max=900.0):
    """Simule un tir purement radial avec coupure des moteurs a t = duree_poussee."""
    atmo = Atmosphere()

    # Creation des etages (4 boosters + etage 2 + etage 3 + capsule)
    boosters = [Etage(3500.0, 40000.0, 1000000.0, 2.82, 333.33) for _ in range(4)]
    etage2 = Etage(6500.0, 105000.0, 1000000.0, 3.42, 350.0)
    etage3 = Etage(2250.0, 25200.0, 300000.0, 2.78, 105.0)
    soyuz = Etage(7000.0, 0.0, 0.0, 2.86, 0.0)

    boosters_detaches = False
    etage2_detache = False
    etage3_detache = False

    etat = etat_initial()
    t = 0.0

    liste_t = []
    liste_h = []
    liste_v_rad = []
    liste_v_tang = []
    liste_acc_g = []

    h_apogee = 0.0
    t_apogee = 0.0
    v_rad_prev = 0.0

    while t <= t_max:
        pos = etat[:3]
        vel = etat[3:]
        r = np.linalg.norm(pos)
        h = r - R_0
        e_r = pos / r  # Vecteur unitaire radial

        # Detachement des boosters s'ils sont vides
        if not boosters_detaches and boosters[0].m_fuel <= 0.0:
            boosters_detaches = True

        # Detachement de l'etage 2 s'il est vide
        if not etage2_detache and etage2.m_fuel <= 0.0:
            etage2_detache = True

        # Calcul de la masse totale et du C_A total des elements encore attaches
        masse_tot = soyuz.m_vide
        ca_tot = soyuz.C_a

        if not boosters_detaches:
            for b in boosters:
                masse_tot += b.m_vide + b.m_fuel
                ca_tot += b.C_a

        if not etage2_detache:
            masse_tot += etage2.m_vide + etage2.m_fuel
            ca_tot += etage2.C_a

        if not etage3_detache:
            masse_tot += etage3.m_vide + etage3.m_fuel
            ca_tot += etage3.C_a

        # Calcul de la poussee radiale si t < duree_poussee
        poussee_tot = 0.0
        if t < duree_poussee:
            if not boosters_detaches:
                for b in boosters:
                    if b.m_fuel > 0.0:
                        poussee_tot += b.poussee
                        b.m_fuel = max(0.0, b.m_fuel - b.fuel_consumption * dt)

            if not etage2_detache and etage2.m_fuel > 0.0:
                poussee_tot += etage2.poussee
                etage2.m_fuel = max(0.0, etage2.m_fuel - etage2.fuel_consumption * dt)

            # Le 3e etage ne s'allume qu'une fois les etages inferieurs detaches
            if boosters_detaches and etage2_detache and not etage3_detache:
                if etage3.m_fuel > 0.0:
                    poussee_tot += etage3.poussee
                    etage3.m_fuel = max(0.0, etage3.m_fuel - etage3.fuel_consumption * dt)

        poussee_vec = poussee_tot * e_r

        # Vitesse radiale et vitesse tangentielle
        v_rad = float(np.dot(vel, e_r))
        v_tang_vec = vel - v_rad * e_r
        v_tang = float(np.linalg.norm(v_tang_vec))

        # Acceleration ressentie par les cosmonautes (en g)
        v_rel = vel - np.cross(OMEGA_VEC, pos)
        rho = atmo.density(h)
        f_aero = -0.5 * rho * ca_tot * np.linalg.norm(v_rel) * v_rel
        acc_cosmo = np.linalg.norm(poussee_vec + f_aero) / (masse_tot * g)

        # Sauvegarde des grandeurs
        liste_t.append(t)
        liste_h.append(h)
        liste_v_rad.append(v_rad)
        liste_v_tang.append(v_tang)
        liste_acc_g.append(acc_cosmo)

        # Detection de l'apogee (quand v_rad passe de positif a negatif)
        if t > 5.0 and v_rad_prev > 0.0 and v_rad <= 0.0 and h_apogee == 0.0:
            h_apogee = h
            t_apogee = t

        v_rad_prev = v_rad

        # Arret si la fusee retombe au sol
        if t > 5.0 and h < 0.0:
            break

        # Integration RK4
        etat = pas_rk4(etat, dt, masse_tot, ca_tot, poussee_vec, atmo)
        t += dt

    return {
        "t": np.array(liste_t),
        "h": np.array(liste_h),
        "v_rad": np.array(liste_v_rad),
        "v_tang": np.array(liste_v_tang),
        "acc_g": np.array(liste_acc_g),
        "h_apogee": h_apogee,
        "t_apogee": t_apogee
    }


# ==========================================
# 4. RECHERCHE PAR DICHOTOMIE DE LA DUREE DE POUSSEE
# ==========================================
if __name__ == "__main__":
    t_min = 50.0
    t_max_search = 150.0

    # Dichotomie sur 25 iterations pour trouver la duree donnant h_apogee = 400 km
    for _ in range(25):
        t_milieu = 0.5 * (t_min + t_max_search)
        res_test = simuler_phase1(duree_poussee=t_milieu, dt=0.5)
        if res_test["h_apogee"] < TARGET_ALTITUDE:
            t_min = t_milieu
        else:
            t_max_search = t_milieu

    duree_optimale = 0.5 * (t_min + t_max_search)
    res = simuler_phase1(duree_poussee=duree_optimale, dt=0.5)

    idx_apo = np.argmax(res["h"])
    print(f"Duree d'acceleration radiale trouvee : {duree_optimale:.2f} s")
    print(f"Altitude maximale (apogee) : {res['h'][idx_apo] / 1000:.2f} km a t = {res['t'][idx_apo]:.1f} s")
    print(f"Vitesse radiale a l'apogee : {res['v_rad'][idx_apo]:.2f} m/s")
    print(f"Vitesse tangentielle a l'apogee : {res['v_tang'][idx_apo]:.2f} m/s (cible orbitale : {V_ORB_TARGET:.2f} m/s)")

    # Affichage des courbes
    fig, axs = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

    axs[0].plot(res["t"], res["h"] / 1000.0, label="Altitude fusee")
    axs[0].axhline(400.0, color="r", linestyle="--", label="Cible 400 km")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Phase 1 : Tir purement radial")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res["t"], res["v_rad"], label="Vitesse radiale (dr/dt)")
    axs[1].plot(res["t"], res["v_tang"], label="Vitesse tangentielle")
    axs[1].set_ylabel("Vitesse [m/s]")
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(res["t"], res["acc_g"], color="orange")
    axs[2].set_ylabel("Acceleration [g]")
    axs[2].set_xlabel("Temps [s]")
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()
