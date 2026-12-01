import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CONSTANTES PHYSIQUES (ton code initial)
# ==========================================
kappa = 0.0034836177811575927
h_0 = 0.0
T_0 = 288.15
rho_0 = 1.225
R_0 = 6371000.0
g = 9.80665
L_B = 0.0065
sideral_day = 86164.0905
omega = 2 * np.pi / sideral_day
GxM_earth = g * (R_0 ** 2)

KOUROU_LAT_DEG = 5 + 14 / 60 + 9.6 / 3600
KOUROU_LON_DEG = -(52 + 46 / 60 + 30 / 3600)
KOUROU_LAT_RAD = np.deg2rad(KOUROU_LAT_DEG)
KOUROU_LON_RAD = np.deg2rad(KOUROU_LON_DEG)

TARGET_ALTITUDE = 400000.0
R_TARGET = R_0 + TARGET_ALTITUDE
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
        self.m_vide = m_vide
        self.m_fuel = m_fuel
        self.poussee = P
        self.C_a = C_a
        self.fuel_consumption = C

    def max_burn_time(self):
        return self.m_fuel / self.fuel_consumption


# ==========================================
# 3. FONCTIONS DE SIMULATION (RK4)
# ==========================================
def etat_initial():
    r = R_0 + h_0
    x = r * np.cos(KOUROU_LAT_RAD) * np.cos(KOUROU_LON_RAD)
    y = r * np.cos(KOUROU_LAT_RAD) * np.sin(KOUROU_LON_RAD)
    z = r * np.sin(KOUROU_LAT_RAD)
    pos = np.array([x, y, z], dtype=float)
    vel = np.cross(OMEGA_VEC, pos)
    return np.concatenate([pos, vel])


def calculer_acceleration(pos, vel, masse_tot, ca_tot, poussee_vec, atmo):
    r = np.linalg.norm(pos)
    h = r - R_0

    a_grav = -(GxM_earth / (r ** 3)) * pos

    v_air = np.cross(OMEGA_VEC, pos)
    v_rel = vel - v_air
    v_rel_norm = np.linalg.norm(v_rel)
    rho = atmo.density(h)

    if rho > 0.0 and v_rel_norm > 0.0:
        a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / masse_tot
    else:
        a_aero = np.zeros(3)

    a_poussee = poussee_vec / masse_tot
    return a_grav + a_aero + a_poussee


def pas_rk4(etat, dt, masse_tot, ca_tot, poussee_vec, atmo):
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


def simuler_phase2(t_turn=25.0, t_horiz=280.0, dt=0.5, t_max=6000.0):
    """
    Simule le lancement complet avec basculement progressif (gravity turn) :
    - 0 <= t < t_turn  : poussee verticale (alpha = 0)
    - t_turn <= t < t_horiz : inclinaison progressive de 0 a 90 degres
    - t >= t_horiz : poussee horizontale (alpha = 90 degres) jusqu'a v_orb
    """
    atmo = Atmosphere()

    boosters = [Etage(3500.0, 40000.0, 1000000.0, 2.82, 333.33) for _ in range(4)]
    etage2 = Etage(6500.0, 105000.0, 1000000.0, 3.42, 350.0)
    etage3 = Etage(2250.0, 25200.0, 300000.0, 2.78, 105.0)
    soyuz = Etage(7000.0, 0.0, 0.0, 2.86, 0.0)

    boosters_detaches = False
    etage2_detache = False
    etage3_detache = False
    orbite_atteinte = False

    etat = etat_initial()
    t = 0.0

    liste_t = []
    liste_h = []
    liste_v_rad = []
    liste_v_tang = []
    liste_angle = []
    liste_acc_g = []
    liste_pos = []

    while t <= t_max:
        pos = etat[:3]
        vel = etat[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        # Repere local radial / tangentiel (prograde)
        e_r = pos / r
        v_rad = float(np.dot(vel, e_r))
        v_tang_vec = vel - v_rad * e_r
        v_tang = float(np.linalg.norm(v_tang_vec))
        e_t = v_tang_vec / v_tang

        # Loi d'inclinaison alpha(t) par rapport a la verticale locale e_r
        if t < t_turn:
            alpha = 0.0
        elif t < t_horiz:
            progression = (t - t_turn) / (t_horiz - t_turn)
            alpha = (np.pi / 2.0) * progression
        else:
            alpha = np.pi / 2.0

        # Direction de poussee dans le plan (e_r, e_t)
        u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t

        # Gestion de la separation des etages
        if not boosters_detaches and boosters[0].m_fuel <= 0.0:
            boosters_detaches = True

        if not etage2_detache and etage2.m_fuel <= 0.0:
            etage2_detache = True

        if not etage3_detache and etage3.m_fuel <= 0.0:
            etage3_detache = True

        # Calcul de la masse totale et du C_A total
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

        # Coupure automatique des moteurs quand la vitesse orbitale cible est atteinte
        v_orb_locale = np.sqrt(GxM_earth / r)
        if not orbite_atteinte and h >= 350000.0 and v_tang >= v_orb_locale:
            orbite_atteinte = True

        # Calcul de la poussee
        poussee_tot = 0.0
        if not orbite_atteinte:
            if not boosters_detaches:
                for b in boosters:
                    if b.m_fuel > 0.0:
                        poussee_tot += b.poussee
                        b.m_fuel = max(0.0, b.m_fuel - b.fuel_consumption * dt)

            if not etage2_detache and etage2.m_fuel > 0.0:
                poussee_tot += etage2.poussee
                etage2.m_fuel = max(0.0, etage2.m_fuel - etage2.fuel_consumption * dt)

            if boosters_detaches and etage2_detache and not etage3_detache:
                if etage3.m_fuel > 0.0:
                    poussee_tot += etage3.poussee
                    etage3.m_fuel = max(0.0, etage3.m_fuel - etage3.fuel_consumption * dt)

        poussee_vec = poussee_tot * u_poussee

        # Acceleration ressentie par les cosmonautes
        v_rel = vel - np.cross(OMEGA_VEC, pos)
        rho = atmo.density(h)
        f_aero = -0.5 * rho * ca_tot * np.linalg.norm(v_rel) * v_rel
        acc_cosmo = np.linalg.norm(poussee_vec + f_aero) / (masse_tot * g)

        # Enregistrement
        liste_t.append(t)
        liste_h.append(h)
        liste_v_rad.append(v_rad)
        liste_v_tang.append(v_tang)
        liste_angle.append(np.rad2deg(alpha))
        liste_acc_g.append(acc_cosmo)
        liste_pos.append(pos.copy())

        if t > 5.0 and h < 0.0:
            break

        etat = pas_rk4(etat, dt, masse_tot, ca_tot, poussee_vec, atmo)
        t += dt

    return {
        "t": np.array(liste_t),
        "h": np.array(liste_h),
        "v_rad": np.array(liste_v_rad),
        "v_tang": np.array(liste_v_tang),
        "angle": np.array(liste_angle),
        "acc_g": np.array(liste_acc_g),
        "pos": np.array(liste_pos)
    }


# ==========================================
# 4. RECHERCHE SIMPLE DES PARAMETRES DE BASCULEMENT
# ==========================================
if __name__ == "__main__":
    # On teste plusieurs instants de debut de basculement t_turn pour viser h ~ 400 km
    meilleur_ecart = 1e12
    meilleur_t_turn = 25.0

    for t_turn_test in np.linspace(10.0, 50.0, 21):
        res_test = simuler_phase2(t_turn=t_turn_test, t_horiz=280.0, dt=1.0, t_max=5800.0)
        if np.min(res_test["h"][10:]) > 100000.0:  # Pas de retombe sur Terre
            h_moy = np.mean(res_test["h"][600:])
            ecart = abs(h_moy - TARGET_ALTITUDE)
            if ecart < meilleur_ecart:
                meilleur_ecart = ecart
                meilleur_t_turn = t_turn_test

    print(f"Meilleur instant de debut de basculement trouve : t_turn = {meilleur_t_turn:.1f} s")

    # Simulation complete sur environ une revolution (~92 min = 5600 s)
    res = simuler_phase2(t_turn=meilleur_t_turn, t_horiz=280.0, dt=0.5, t_max=5600.0)

    h_orb = res["h"][res["t"] > 600.0]
    vt_orb = res["v_tang"][res["t"] > 600.0]
    print(f"Altitude orbitale min / max : {np.min(h_orb)/1000:.1f} km / {np.max(h_orb)/1000:.1f} km")
    print(f"Vitesse tangentielle moyenne en orbite : {np.mean(vt_orb):.1f} m/s (cible : {V_ORB_TARGET:.1f} m/s)")
    print(f"Acceleration maximale subie par les cosmonautes : {np.max(res['acc_g']):.2f} g")

    # Graphiques de la phase propulsee (0 -> 600 s) et de l'orbite
    masque_ascension = res["t"] <= 600.0

    fig, axs = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

    axs[0].plot(res["t"][masque_ascension], res["h"][masque_ascension] / 1000.0, label="Altitude")
    axs[0].axhline(400.0, color="r", linestyle="--", label="Cible 400 km")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Phase 2 : Ascension avec Gravity Turn")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res["t"][masque_ascension], res["v_tang"][masque_ascension], label="Vitesse tangentielle")
    axs[1].plot(res["t"][masque_ascension], res["v_rad"][masque_ascension], label="Vitesse radiale")
    axs[1].axhline(V_ORB_TARGET, color="g", linestyle="--", label="Vitesse orbitale cible")
    axs[1].set_ylabel("Vitesse [m/s]")
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(res["t"][masque_ascension], res["acc_g"][masque_ascension], color="orange", label="Facteur de charge")
    axs[2].set_ylabel("Acceleration [g]")
    axs[2].set_xlabel("Temps [s]")
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()

    # Vue 2D de l'orbite dans le plan equatorial (X, Y)
    plt.figure(figsize=(6, 6))
    theta_terre = np.linspace(0, 2 * np.pi, 300)
    plt.plot(R_0 * np.cos(theta_terre) / 1000.0, R_0 * np.sin(theta_terre) / 1000.0, "b-", label="Terre")
    plt.plot(R_TARGET * np.cos(theta_terre) / 1000.0, R_TARGET * np.sin(theta_terre) / 1000.0, "r--", label="Orbite cible 400 km")
    plt.plot(res["pos"][:, 0] / 1000.0, res["pos"][:, 1] / 1000.0, "k-", label="Trajectoire Soyouz")
    plt.axis("equal")
    plt.xlabel("X [km]")
    plt.ylabel("Y [km]")
    plt.title("Trajectoire autour de la Terre (projection equatoriale)")
    plt.legend()
    plt.grid(True)
    plt.show()
