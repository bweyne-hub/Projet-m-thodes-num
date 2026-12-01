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
# 3. SOLVEUR RK4 (FORME DEMANDÉE)
# ==========================================
def derivatives_rk_4(derivatives, x, y, h):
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


# ==========================================
# 4. ETAT INITIAL ET DÉRIVÉES (PHASE 2)
# ==========================================
def etat_initial():
    r = R_0 + h_0
    x = r * np.cos(KOUROU_LAT_RAD) * np.cos(KOUROU_LON_RAD)
    y = r * np.cos(KOUROU_LAT_RAD) * np.sin(KOUROU_LON_RAD)
    z = r * np.sin(KOUROU_LAT_RAD)
    pos = np.array([x, y, z], dtype=float)
    vel = np.cross(OMEGA_VEC, pos)
    return np.concatenate([pos, vel])


def simuler_phase2(t_turn=25.0, t_horiz=280.0, dt=1.0, t_max=5600.0):
    atmo = Atmosphere()

    m_v_b, m_f_b, P_b, ca_b, C_b = 3500.0, 40000.0, 1000000.0, 2.82, 333.33
    m_v_2, m_f_2, P_2, ca_2, C_2 = 6500.0, 105000.0, 1000000.0, 3.42, 350.0
    m_v_3, m_f_3, P_3, ca_3, C_3 = 2250.0, 25200.0, 300000.0, 2.78, 105.0
    m_v_s, ca_s = 7000.0, 2.86

    t_fin_b = m_f_b / C_b
    t_fin_2 = m_f_2 / C_2
    t_fin_3 = m_f_3 / C_3

    instants = sorted(list(set(
        [0.0, t_max]
        + [t for t in [t_turn, t_horiz, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < t_max]
    )))

    t_all = []
    y_all = []
    y_courant = etat_initial()
    moteur_coupe = False

    for i in range(len(instants) - 1):
        t_debut = instants[i]
        t_fin = instants[i + 1]

        pos_d = y_courant[:3]
        vel_d = y_courant[3:]
        r_d = np.linalg.norm(pos_d)
        h_d = r_d - R_0
        e_r_d = pos_d / r_d
        vr_d = np.dot(vel_d, e_r_d)
        vt_d = np.linalg.norm(vel_d - vr_d * e_r_d)

        # Coupure des moteurs si on a atteint l'altitude et la vitesse orbitale
        if h_d >= 350000.0 and vt_d >= np.sqrt(GxM_earth / r_d):
            moteur_coupe = True

        boosters_actifs = (not moteur_coupe) and (t_debut < t_fin_b)
        etage2_actif = (not moteur_coupe) and (t_debut < t_fin_2)
        etage3_actif = (not moteur_coupe) and (t_debut >= t_fin_2) and (t_debut < t_fin_2 + t_fin_3)

        fuel_b = max(0.0, m_f_b - C_b * min(t_debut, t_fin_b))
        fuel_2 = max(0.0, m_f_2 - C_2 * min(t_debut, t_fin_2))
        fuel_3 = max(0.0, m_f_3 - C_3 * max(0.0, min(t_debut - t_fin_2, t_fin_3)))

        masse_tot = m_v_s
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

        debit_tot = 0.0
        poussee_tot = 0.0
        if not moteur_coupe:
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

            # Repere local radial / tangentiel
            e_r = pos / r
            v_rad = np.dot(vel, e_r)
            v_tang_vec = vel - v_rad * e_r
            v_tang_norm = np.linalg.norm(v_tang_vec)
            e_t = v_tang_vec / v_tang_norm if v_tang_norm > 0.0 else np.zeros(3)

            # Angle d'inclinaison alpha par rapport a la verticale locale e_r
            if t_local < t_turn:
                alpha = 0.0
            elif t_local < t_horiz:
                alpha = (np.pi / 2.0) * (t_local - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t

            m_t = max(m_v_s, masse_tot - debit_tot * (t_local - t_debut))

            a_grav = -(GxM_earth / (r ** 3)) * pos

            v_air = np.cross(OMEGA_VEC, pos)
            v_rel = vel - v_air
            v_rel_norm = np.linalg.norm(v_rel)
            rho = atmo.density(h)
            if rho > 0.0 and v_rel_norm > 0.0:
                a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / m_t
            else:
                a_aero = np.zeros(3)

            a_poussee = (poussee_tot / m_t) * u_poussee
            acc = a_grav + a_aero + a_poussee
            return np.concatenate([vel, acc])

        X_seg, Y_seg = rk_4(derivatives, t_debut, y_courant, t_fin, dt)

        if len(t_all) > 0:
            X_seg = X_seg[1:]
            Y_seg = Y_seg[1:]

        t_all.extend(X_seg)
        y_all.extend(Y_seg)
        y_courant = Y_seg[-1]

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

    return {
        "t": t_arr,
        "h": h_arr,
        "v_rad": v_rad_arr,
        "v_tang": v_tang_arr,
        "pos": pos_arr,
    }


if __name__ == "__main__":
    res = simuler_phase2(t_turn=25.0, t_horiz=280.0, dt=1.0, t_max=5600.0)

    masque_orb = res["t"] > 600.0
    if np.any(masque_orb):
        print(f"Altitude min / max apres ascension : {np.min(res['h'][masque_orb])/1000:.1f} km / {np.max(res['h'][masque_orb])/1000:.1f} km")
        print(f"Vitesse tangentielle moyenne : {np.mean(res['v_tang'][masque_orb]):.1f} m/s (cible : {V_ORB_TARGET:.1f} m/s)")

    fig, axs = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    masque_asc = res["t"] <= 600.0
    axs[0].plot(res["t"][masque_asc], res["h"][masque_asc] / 1000.0, label="Altitude")
    axs[0].axhline(400.0, color="r", linestyle="--", label="Cible 400 km")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Phase 2 : Gravity Turn avec rk_4")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res["t"][masque_asc], res["v_tang"][masque_asc], label="Vitesse tangentielle")
    axs[1].axhline(V_ORB_TARGET, color="g", linestyle="--", label="Vitesse orbitale cible")
    axs[1].set_ylabel("Vitesse [m/s]")
    axs[1].set_xlabel("Temps [s]")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()