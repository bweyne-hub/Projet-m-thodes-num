import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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
# 3. SOLVEUR RK4 (TA FORME EXACTE)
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
# 4. ETAT INITIAL ET CHUTE DES DEBRIS
# ==========================================
def etat_initial():
    r = R_0 + h_0
    x = r * np.cos(KOUROU_LAT_RAD) * np.cos(KOUROU_LON_RAD)
    y = r * np.cos(KOUROU_LAT_RAD) * np.sin(KOUROU_LON_RAD)
    z = r * np.sin(KOUROU_LAT_RAD)
    pos = np.array([x, y, z], dtype=float)
    vel = np.cross(OMEGA_VEC, pos)
    return np.concatenate([pos, vel])


def simuler_debris(etat_separation, t_sep, m_vide, ca_debris, t_fin_simu, dt=1.0):
    atmo = Atmosphere()

    def derivatives_debris(t, etat):
        pos = etat[:3]
        vel = etat[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        a_grav = -(GxM_earth / (r ** 3)) * pos

        v_air = np.cross(OMEGA_VEC, pos)
        v_rel = vel - v_air
        v_rel_norm = np.linalg.norm(v_rel)
        rho = atmo.density(h)
        if rho > 0.0 and v_rel_norm > 0.0:
            a_aero = -0.5 * rho * ca_debris * v_rel_norm * v_rel / m_vide
        else:
            a_aero = np.zeros(3)

        return np.concatenate([vel, a_grav + a_aero])

    X_deb, Y_deb = rk_4(derivatives_debris, t_sep, etat_separation.copy(), t_fin_simu, dt)

    r_deb = np.linalg.norm(Y_deb[:, :3], axis=1)
    h_deb = r_deb - R_0
    indices_sol = np.where(h_deb <= 0.0)[0]
    if len(indices_sol) > 0:
        idx_impact = indices_sol[0]
        X_deb = X_deb[:idx_impact + 1]
        Y_deb = Y_deb[:idx_impact + 1]

    return X_deb, Y_deb


# ==========================================
# 5. SIMULATION COMPLETE + ORDINATEUR DE BORD
# ==========================================
def simuler_mission_complete(
    t_turn=25.0,
    t_horiz=280.0,
    dt=1.0,
    t_max=11500.0,
    activer_ordinateur_bord=True
):
    atmo = Atmosphere()

    m_v_b, m_f_b, P_b, ca_b, C_b = 3500.0, 40000.0, 1000000.0, 2.82, 333.33
    m_v_2, m_f_2, P_2, ca_2, C_2 = 6500.0, 105000.0, 1000000.0, 3.42, 350.0
    m_v_3, m_f_3, P_3, ca_3, C_3 = 2250.0, 25200.0, 300000.0, 2.78, 105.0
    m_v_s, ca_s = 7000.0, 2.86

    t_fin_b = m_f_b / C_b
    t_fin_2 = m_f_2 / C_2
    t_fin_3 = m_f_3 / C_3

    instants_ascension = sorted(list(set(
        [0.0, 600.0]
        + [t for t in [t_turn, t_horiz, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < 600.0]
    )))

    t_all = []
    y_all = []
    acc_cosmo_all = []
    etat_corr_all = []

    y_courant = etat_initial()
    moteur_coupe = False

    etat_sep_boosters = None
    t_sep_boosters = None
    etat_sep_etage2 = None
    t_sep_etage2 = None

    for i in range(len(instants_ascension) - 1):
        t_debut = instants_ascension[i]
        t_fin = instants_ascension[i + 1]

        if abs(t_debut - t_fin_b) < 1e-6 and etat_sep_boosters is None:
            etat_sep_boosters = y_courant.copy()
            t_sep_boosters = t_debut

        if abs(t_debut - t_fin_2) < 1e-6 and etat_sep_etage2 is None:
            etat_sep_etage2 = y_courant.copy()
            t_sep_etage2 = t_debut

        pos_d = y_courant[:3]
        vel_d = y_courant[3:]
        r_d = np.linalg.norm(pos_d)
        h_d = r_d - R_0
        e_r_d = pos_d / r_d
        vr_d = np.dot(vel_d, e_r_d)
        vt_d = np.linalg.norm(vel_d - vr_d * e_r_d)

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

        def direction_poussee(t_local, pos, vel):
            r = np.linalg.norm(pos)
            e_r = pos / r
            v_rad = np.dot(vel, e_r)
            v_tang_vec = vel - v_rad * e_r
            v_tang_norm = np.linalg.norm(v_tang_vec)
            e_t = v_tang_vec / v_tang_norm if v_tang_norm > 0.0 else np.zeros(3)

            if t_local < t_turn:
                alpha = 0.0
            elif t_local < t_horiz:
                alpha = (np.pi / 2.0) * (t_local - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            return np.cos(alpha) * e_r + np.sin(alpha) * e_t

        def derivatives_asc(t_local, etat):
            pos = etat[:3]
            vel = etat[3:]
            r = np.linalg.norm(pos)
            h = r - R_0

            u_poussee = direction_poussee(t_local, pos, vel)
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
            return np.concatenate([vel, a_grav + a_aero + a_poussee])

        X_seg, Y_seg = rk_4(derivatives_asc, t_debut, y_courant, t_fin, dt)

        for k in range(len(X_seg)):
            if len(t_all) > 0 and k == 0:
                continue
            tk = X_seg[k]
            pos_k = Y_seg[k, :3]
            vel_k = Y_seg[k, 3:]
            rk = np.linalg.norm(pos_k)
            hk = rk - R_0
            mk = max(m_v_s, masse_tot - debit_tot * (tk - t_debut))
            u_pk = direction_poussee(tk, pos_k, vel_k)

            v_rel_k = vel_k - np.cross(OMEGA_VEC, pos_k)
            rho_k = atmo.density(hk)
            f_aero_k = -0.5 * rho_k * ca_tot * np.linalg.norm(v_rel_k) * v_rel_k
            f_poussee_k = poussee_tot * u_pk

            acc_g_k = np.linalg.norm(f_poussee_k + f_aero_k) / (mk * g)
            t_all.append(tk)
            y_all.append(Y_seg[k])
            acc_cosmo_all.append(acc_g_k)
            etat_corr_all.append(0)

        y_courant = Y_seg[-1]

    # ==========================================================
    # PHASE ORBITALE + ORDINATEUR DE BORD
    # ==========================================================
    masse_capsule = m_v_s
    ca_capsule = ca_s
    poussee_attitude = 15000.0
    nb_corrections = 0

    t_orb = t_all[-1]
    dt_orb = 2.0

    while t_orb < t_max:
        pos = y_courant[:3]
        vel = y_courant[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        if h < 0.0:
            break

        e_r = pos / r
        v_rad = np.dot(vel, e_r)
        v_tang_vec = vel - v_rad * e_r
        v_tang = np.linalg.norm(v_tang_vec)
        e_t = v_tang_vec / v_tang if v_tang > 0.0 else np.zeros(3)

        f_corr = np.zeros(3)
        correction_active = 0
        if activer_ordinateur_bord:
            erreur_h = TARGET_ALTITUDE - h
            erreur_vt = V_ORB_TARGET - v_tang
            erreur_vr = -v_rad

            if abs(erreur_h) > 2000.0 or abs(erreur_vt) > 5.0 or abs(erreur_vr) > 5.0:
                nb_corrections += 1
                correction_active = 1
                u_rad = np.clip(0.02 * erreur_h + 200.0 * erreur_vr, -poussee_attitude, poussee_attitude)
                u_tang = np.clip(300.0 * erreur_vt + 0.01 * erreur_h, -poussee_attitude, poussee_attitude)
                f_corr = u_rad * e_r + u_tang * e_t

        def derivatives_orb(t_local, etat):
            p = etat[:3]
            v = etat[3:]
            rn = np.linalg.norm(p)
            hn = rn - R_0
            a_g = -(GxM_earth / (rn ** 3)) * p

            v_air = np.cross(OMEGA_VEC, p)
            v_rel = v - v_air
            v_rel_n = np.linalg.norm(v_rel)
            rho = atmo.density(hn)
            if rho > 0.0 and v_rel_n > 0.0:
                a_a = -0.5 * rho * ca_capsule * v_rel_n * v_rel / masse_capsule
            else:
                a_a = np.zeros(3)

            return np.concatenate([v, a_g + a_a + f_corr / masse_capsule])

        y_cour