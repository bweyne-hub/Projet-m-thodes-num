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
        Temps de combustion de tout le carburant d'un etage.
        """
        return self.m_fuel / self.fuel_consumption


def derivatives_rk_4(derivatives, x, y, h):
    """
    Implementation de RUnge-Kutta d'ordre 4.
    """
    k_1 = derivatives(x, y)
    k_2 = derivatives(x + h / 2, y + h / 2 * k_1)
    k_3 = derivatives(x + h / 2, y + h / 2 * k_2)
    k_4 = derivatives(x + h, y + h * k_3)
    return (k_1 + 2 * k_2 + 2 * k_3 + k_4) / 6


def rk_4(derivatives, x, y, x_max, h):
    X = []
    Y = []
    X.append(x)
    Y.append(y)
    while x < x_max:
        y = y + h * derivatives_rk_4(derivatives, x, y, h)
        x = x + h
        X.append(x)
        Y.append(y)
    return np.array(X), np.array(Y)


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

def simuler_phase1(duree_poussee, dt=0.5, t_max=900.0):
    """
    Simule la Phase 1 par morceaux entre chaque evenement (allumage / detachement / coupure)
    en utilisant directement rk_4(derivatives, x, y, x_max, h).
    """
    atmo = Atmosphere()

    # Parametres fixes des etages : m_v_i = masse à vide, m_f_i = masse de carburant embarquée,
    # P_i = poussée, ca_i = coeff. aerodynamique, C_i = debit
    m_v_b, m_f_b, P_b, ca_b, C_b = 3500.0, 40000.0, 1000000.0, 2.82, 333.33
    m_v_2, m_f_2, P_2, ca_2, C_2 = 6500.0, 105000.0, 1000000.0, 3.42, 350.0
    m_v_3, m_f_3, P_3, ca_3, C_3 = 2250.0, 25200.0, 300000.0, 2.78, 105.0
    m_v_s, ca_s = 7000.0, 2.86

    t_fin_b = m_f_b / C_b   # ~120 s
    t_fin_2 = m_f_2 / C_2   # ~300 s
    t_fin_3 = m_f_3 / C_3   # ~240 s

    # Instants importants pour decouper l'integration en segments reguliers
    instants = sorted(list(set(
        [0.0, t_max]
        + [t for t in [duree_poussee, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < t_max]
    )))

    t_all = []
    y_all = []
    y_courant = etat_initial()

    for i in range(len(instants) - 1):
        t_debut = instants[i]
        t_fin = instants[i + 1]

        # Masses et poussee actives sur l'intervalle [t_debut, t_fin]
        boosters_actifs = (t_debut < t_fin_b)
        etage2_actif = (t_debut < t_fin_2)
        etage3_actif = (t_debut >= t_fin_2) and (t_debut < t_fin_2 + t_fin_3)

        # Carburant restant au debut du segment
        fuel_b = max(0.0, m_f_b - C_b * min(t_debut, t_fin_b))
        fuel_2 = max(0.0, m_f_2 - C_2 * min(t_debut, t_fin_2))
        fuel_3 = max(0.0, m_f_3 - C_3 * max(0.0, min(t_debut - t_fin_2, t_fin_3)))

        # Masse et C_A (on garde la masse a vide d'un etage tant qu'il n'est pas vide)
        masse_tot = m_v_s + ca_s * 0.0
        ca_tot = ca_s

        if t_debut <= t_fin_b:
            masse_tot += 4 * (m_v_b + fuel_b)
            ca_tot += 4 * ca_b

        if t_debut <= t_fin_2:
            masse_tot += (m_v_2 + fuel_2)
            ca_tot += ca_2

        if t_debut <= t_fin_2 + t_fin_3:
            masse_tot += (m_v_3 + fuel_3)
            ca_tot += ca_3

        # Debit de masse moyen sur ce segment
        debit_tot = 0.0
        poussee_tot = 0.0
        if t_debut < duree_poussee:
            if boosters_actifs:
                poussee_tot += 4 * P_b
                debit_tot += 4 * C_b
            if etage2_actif:
                poussee_tot += P_2
                debit_tot += C_2
            if etage3_actif:
                poussee_tot += P_3
                debit_tot += C_3

        def derivatives(t_local, etat):
            pos = etat[:3]
            vel = etat[3:]
            r = np.linalg.norm(pos)
            h = r - R_0
            e_r = pos / r

            # Masse estimee a t_local sur le segment
            m_t = max(m_v_s, masse_tot - debit_tot * (t_local - t_debut))

            # Gravite
            a_grav = -(GxM_earth / (r ** 3)) * pos

            # Frottements de l'air (l'air tourne avec la Terre)
            v_air = np.cross(omega_vec, pos)
            v_rel = vel - v_air
            v_rel_norm = np.linalg.norm(v_rel)
            rho = atmo.density(h)
            if rho > 0.0 and v_rel_norm > 0.0:
                a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / m_t
            else:
                a_aero = np.zeros(3)

            # Poussee purement radiale
            a_poussee = (poussee_tot / m_t) * e_r

            acc = a_grav + a_aero + a_poussee
            return np.concatenate([vel, acc])

        X_seg, Y_seg = rk_4(derivatives, t_debut, y_courant, t_fin, dt)

        # Evite de doubler le point de jonction entre deux segments
        if len(t_all) > 0:
            X_seg = X_seg[1:]
            Y_seg = Y_seg[1:]

        t_all.extend(X_seg)
        y_all.extend(Y_seg)
        y_courant = Y_seg[-1]

        # Arret si la fusee retombe sous l'altitude 0
        r_actuel = np.linalg.norm(y_courant[:3])
        if t_fin > 5.0 and (r_actuel - R_0) < 0.0:
            break

    t_arr = np.array(t_all)
    y_arr = np.array(y_all)
    pos_arr = y_arr[:, :3]
    vel_arr = y_arr[:, 3:]

    r_arr = np.linalg.norm(pos_arr, axis=1)
    h_arr = r_arr - R_0

    v_rad_arr = np.zeros(len(t_arr))
    v_tang_arr = np.zeros(len(t_arr))
    for k in range(len(t_arr)):
        e_r = pos_arr[k] / r_arr[k]
        vr = np.dot(vel_arr[k], e_r)
        v_rad_arr[k] = vr
        v_tang_arr[k] = np.linalg.norm(vel_arr[k] - vr * e_r)

    idx_apo = int(np.argmax(h_arr))
    return {
        "t": t_arr,
        "h": h_arr,
        "v_rad": v_rad_arr,
        "v_tang": v_tang_arr,
        "h_apogee": h_arr[idx_apo],
        "t_apogee": t_arr[idx_apo],
        "vr_apogee": v_rad_arr[idx_apo],
        "vt_apogee": v_tang_arr[idx_apo],
    }


if __name__ == "__main__":
    # Recherche par dichotomie de la duree de poussee radiale pour viser 400 km
    t_min = 50.0
    t_max_search = 150.0

    for _ in range(25):
        t_milieu = 0.5 * (t_min + t_max_search)
        res_test = simuler_phase1(duree_poussee=t_milieu, dt=0.5)
        if res_test["h_apogee"] < target_altitude:
            t_min = t_milieu
        else:
            t_max_search = t_milieu

    duree_opt = 0.5 * (t_min + t_max_search)
    res = simuler_phase1(duree_poussee=duree_opt, dt=0.5)

    print(f"Duree de poussee radiale : {duree_opt:.2f} s")
    print(f"Altitude max : {res['h_apogee'] / 1000:.2f} km a t = {res['t_apogee']:.1f} s")
    print(f"Vitesse radiale a l'apogee : {res['vr_apogee']:.2f} m/s")
    print(f"Vitesse tangentielle a l'apogee : {res['vt_apogee']:.2f} m/s (cible : {v_orb_target:.2f} m/s)")

    fig, axs = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axs[0].plot(res["t"], res["h"] / 1000.0, label="Altitude")
    axs[0].axhline(400.0, color="r", linestyle="--", label="Cible 400 km")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Phase 1 avec rk_4(derivatives, x, y, x_max, h)")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res["t"], res["v_rad"], label="Vitesse radiale")
    axs[1].plot(res["t"], res["v_tang"], label="Vitesse tangentielle")
    axs[1].set_ylabel("Vitesse [m/s]")
    axs[1].set_xlabel("Temps [s]")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()

