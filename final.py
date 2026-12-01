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
        self.m_vide = m_vide
        self.m_fuel = m_fuel
        self.poussee = P
        self.C_a = C_a
        self.fuel_consumption = C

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
    """
    Simule la retombée balistique d'un etage vide apres sa separation (sans poussee).
    Retourne le tableau des temps et des etats jusqu'a l'impact au sol (h <= 0).
    """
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

    # On coupe la trajectoire des que le debris touche la Terre (h <= 0)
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
    """
    Simule :
    - L'ascension avec gravity turn (0 -> ~540 s)
    - La separation et la chute des boosters et de l'etage 2
    - L'orbite sur ~2 revolutions avec ou sans ordinateur de bord
    - L'acceleration subie par les cosmonautes
    """
    atmo = Atmosphere()

    # Parametres des etages (enonce)
    m_v_b, m_f_b, P_b, ca_b, C_b = 3500.0, 40000.0, 1000000.0, 2.82, 333.33
    m_v_2, m_f_2, P_2, ca_2, C_2 = 6500.0, 105000.0, 1000000.0, 3.42, 350.0
    m_v_3, m_f_3, P_3, ca_3, C_3 = 2250.0, 25200.0, 300000.0, 2.78, 105.0
    m_v_s, ca_s = 7000.0, 2.86

    t_fin_b = m_f_b / C_b            # ~120 s
    t_fin_2 = m_f_2 / C_2            # ~300 s
    t_fin_3 = m_f_3 / C_3            # ~240 s (fin propulsion max a 540 s)

    # Phase 1 : Ascension propulsee decoupee aux evenements
    instants_ascension = sorted(list(set(
        [0.0, 600.0]
        + [t for t in [t_turn, t_horiz, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < 600.0]
    )))

    t_all = []
    y_all = []
    acc_cosmo_all = []

    y_courant = etat_initial()
    moteur_coupe = False

    etat_sep_boosters = None
    t_sep_boosters = None
    etat_sep_etage2 = None
    t_sep_etage2 = None

    for i in range(len(instants_ascension) - 1):
        t_debut = instants_ascension[i]
        t_fin = instants_ascension[i + 1]

        # Sauvegarde de l'etat au moment de la separation des boosters et de l'etage 2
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

        # Coupure principale des moteurs quand la vitesse orbitale cible est atteinte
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

        # Calcul de l'acceleration ressentie par les cosmonautes sur ce segment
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

        y_courant = Y_seg[-1]

    # ==========================================================
    # PHASE ORBITALE + ORDINATEUR DE BORD (t = 600 s -> t_max)
    # ==========================================================
    # Apres 600 s, le 3e etage est largue : seule la capsule Soyuz (7000 kg) reste
    masse_capsule = m_v_s
    ca_capsule = ca_s
    poussee_attitude = 15000.0  # Petits propulseurs de correction de la capsule [N]
    nb_corrections = 0

    t_orb = t_all[-1]
    dt_orb = 2.0

    while t_orb < t_max:
        pos = y_courant[:3]
        vel = y_courant[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        # Arret si la capsule retombe sur Terre
        if h < 0.0:
            break

        e_r = pos / r
        v_rad = np.dot(vel, e_r)
        v_tang_vec = vel - v_rad * e_r
        v_tang = np.linalg.norm(v_tang_vec)
        e_t = v_tang_vec / v_tang if v_tang > 0.0 else np.zeros(3)

        # --- ORDINATEUR DE BORD (correcteur proportionnel simple) ---
        f_corr = np.zeros(3)
        if activer_ordinateur_bord:
            erreur_h = TARGET_ALTITUDE - h          # positif si trop bas
            erreur_vt = V_ORB_TARGET - v_tang       # positif si trop lent
            erreur_vr = -v_rad                      # on veut v_rad = 0

            # Declenchement si l'altitude s'ecarte de plus de 2 km ou la vitesse de 5 m/s
            if abs(erreur_h) > 2000.0 or abs(erreur_vt) > 5.0 or abs(erreur_vr) > 5.0:
                nb_corrections += 1
                # Commande proportionnelle saturee a la poussee max des propulseurs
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

        y_courant = y_courant + dt_orb * derivatives_rk_4(derivatives_orb, t_orb, y_courant, dt_orb)
        t_orb += dt_orb

        # Acceleration ressentie (quasi 0 g en chute libre, legers pics lors des corrections)
        v_rel = y_courant[3:] - np.cross(OMEGA_VEC, y_courant[:3])
        rho = atmo.density(np.linalg.norm(y_courant[:3]) - R_0)
        f_aero = -0.5 * rho * ca_capsule * np.linalg.norm(v_rel) * v_rel
        acc_g = np.linalg.norm(f_corr + f_aero) / (masse_capsule * g)

        t_all.append(t_orb)
        y_all.append(y_courant.copy())
        acc_cosmo_all.append(acc_g)

    # Simulation de la chute des debris (boosters et 2e etage)
    t_deb_b, y_deb_b = simuler_debris(etat_sep_boosters, t_sep_boosters, m_v_b, ca_b, 900.0, dt=1.0)
    t_deb_2, y_deb_2 = simuler_debris(etat_sep_etage2, t_sep_etage2, m_v_2, ca_2, 1200.0, dt=1.0)

    return {
        "t": np.array(t_all),
        "y": np.array(y_all),
        "acc_g": np.array(acc_cosmo_all),
        "t_deb_b": t_deb_b,
        "y_deb_b": y_deb_b,
        "t_deb_2": t_deb_2,
        "y_deb_2": y_deb_2,
        "nb_corrections": nb_corrections,
    }


# ==========================================
# 6. ANALYSE, GRAPHIQUES ET LES 2 ANIMATIONS
# ==========================================
if __name__ == "__main__":
    # Comparaison SANS et AVEC ordinateur de bord sur ~2 orbites (11500 s)
    res_sans = simuler_mission_complete(t_turn=25.0, t_horiz=280.0, dt=1.0, t_max=11500.0, activer_ordinateur_bord=False)
    res_avec = simuler_mission_complete(t_turn=25.0, t_horiz=280.0, dt=1.0, t_max=11500.0, activer_ordinateur_bord=True)

    r_sans = np.linalg.norm(res_sans["y"][:, :3], axis=1)
    h_sans = (r_sans - R_0) / 1000.0

    r_avec = np.linalg.norm(res_avec["y"][:, :3], axis=1)
    h_avec = (r_avec - R_0) / 1000.0

    masque_orb = res_avec["t"] > 600.0
    print("=== BILAN DE STABILITE DE L'ORBITE ===")
    print(f"Sans ordinateur de bord : altitude min = {np.min(h_sans[res_sans['t'] > 600]):.1f} km, max = {np.max(h_sans[res_sans['t'] > 600]):.1f} km")
    print(f"Avec ordinateur de bord : altitude min = {np.min(h_avec[masque_orb]):.1f} km, max = {np.max(h_avec[masque_orb]):.1f} km")
    print(f"Nombre d'impulsions de correction de l'ordinateur de bord : {res_avec['nb_corrections']}")
    print(f"Acceleration maximale subie par les cosmonautes : {np.max(res_avec['acc_g']):.2f} g")

    # ------------------------------------------
    # GRAPHIQUES STATIQUES : STABILITE & FACTEUR DE CHARGE
    # ------------------------------------------
    fig_stat, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    axs[0].plot(res_sans["t"] / 60.0, h_sans, "--", color="gray", label="Sans ordinateur de bord")
    axs[0].plot(res_avec["t"] / 60.0, h_avec, "-", color="blue", label="Avec ordinateur de bord")
    axs[0].axhline(400.0, color="red", linestyle=":", label="Orbite cible (400 km)")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Stabilite de l'orbite et effet de l'ordinateur de bord")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res_avec["t"] / 60.0, res_avec["acc_g"], color="orange", label="Facteur de charge cosmonautes")
    axs[1].set_ylabel("Acceleration ressentie [g]")
    axs[1].set_xlabel("Temps [min]")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()

    # ------------------------------------------
    # ANIMATION 1 : DECOLLAGE ET CHUTE DES ETAGES (PLAN FIXE ZONE DE LANCEMENT)
    # ------------------------------------------
    # On projette les positions dans un repere local lie a Kourou au moment du tir :
    # - axe vertical : altitude h = ||r|| - R_0
    # - axe horizontal : distance parcourue le long de la surface depuis Kourou
    pos_kourou = etat_initial()[:3]
    u_vertical = pos_kourou / np.linalg.norm(pos_kourou)
    v_kourou = np.cross(OMEGA_VEC, pos_kourou)
    u_est = v_kourou / np.linalg.norm(v_kourou)  # Direction horizontale vers l'Est

    def projeter_plan_lancement(pos_array):
        # Coordonnees locales approximatives en km autour de la zone de lancement
        rel = pos_array - pos_kourou
        x_horiz = np.dot(rel, u_est) / 1000.0
        y_alt = (np.linalg.norm(pos_array, axis=1) - R_0) / 1000.0
        return x_horiz, y_alt

    # On garde les 900 premieres secondes pour visualiser le decollage et la chute des etages
    masque_900 = res_avec["t"] <= 900.0
    t_anim1 = res_avec["t"][masque_900]
    x_fusee, y_fusee = projeter_plan_lancement(res_avec["y"][masque_900, :3])
    x_deb_b, y_deb_b = projeter_plan_lancement(res_avec["y_deb_b"][:, :3])
    x_deb_2, y_deb_2 = projeter_plan_lancement(res_avec["y_deb_2"][:, :3])

    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.set_xlim(-50, max(np.max(x_fusee), np.max(x_deb_2)) + 100)
    ax1.set_ylim(-10, 450)
    ax1.axhline(0, color="green", linewidth=2, label="Sol (Kourou)")
    ax1.axhline(400, color="red", linestyle="--", alpha=0.5, label="Altitude cible 400 km")

    ligne_fusee, = ax1.plot([], [], "b-", linewidth=2, label="Fusee / Capsule Soyuz")
    point_fusee, = ax1.plot([], [], "bo", markersize=7)
    ligne_deb_b, = ax1.plot([], [], "r--", linewidth=1.5, label="Chute Boosters (etage 1)")
    point_deb_b, = ax1.plot([], [], "rx", markersize=7)
    ligne_deb_2, = ax1.plot([], [], "m--", linewidth=1.5, label="Chute Etage 2")
    point_deb_2, = ax1.plot([], [], "mx", markersize=7)
    texte_t1 = ax1.text(0.03, 0.92, "", transform=ax1.transAxes)

    ax1.set_xlabel("Distance horizontale depuis le pas de tir [km]")
    ax1.set_ylabel("Altitude [km]")
    ax1.set_title("Animation 1 : Decollage et separation/chute des etages")
    ax1.legend(loc="lower right")
    ax1.grid(True)

    def update_anim1(frame):
        t_courant = t_anim1[frame]

        # Fusee
        ligne_fusee.set_data(x_fusee[:frame + 1], y_fusee[:frame + 1])
        point_fusee.set_data([x_fusee[frame]], [y_fusee[frame]])

        # Boosters (visibles apres t = 120 s)
        idx_b = np.where(res_avec["t_deb_b"] <= t_courant)[0]
        if len(idx_b) > 0:
            k_b = idx_b[-1]
            ligne_deb_b.set_data(x_deb_b[:k_b + 1], y_deb_b[:k_b + 1])
            point_deb_b.set_data([x_deb_b[k_b]], [y_deb_b[k_b]])

        # Etage 2 (visible apres t = 300 s)
        idx_2 = np.where(res_avec["t_deb_2"] <= t_courant)[0]
        if len(idx_2) > 0:
            k_2 = idx_2[-1]
            ligne_deb_2.set_data(x_deb_2[:k_2 + 1], y_deb_2[:k_2 + 1])
            point_deb_2.set_data([x_deb_2[k_2]], [y_deb_2[k_2]])

        texte_t1.set_text(f"t = {t_courant:.0f} s")
        return ligne_fusee, point_fusee, ligne_deb_b, point_deb_b, ligne_deb_2, point_deb_2, texte_t1

    anim1 = FuncAnimation(fig1, update_anim1, frames=range(0, len(t_anim1), 5), interval=40, blit=True)
    plt.show()

    # ------------------------------------------
    # ANIMATION 2 : TRAJECTOIRE AUTOUR DE LA TERRE EN FONCTION DU TEMPS
    # ------------------------------------------
    pos_orb = res_avec["y"][:, :3] / 1000.0  # en km
    t_orb_arr = res_avec["t"]

    fig2, ax2 = plt.subplots(figsize=(7, 7))
    theta = np.linspace(0, 2 * np.pi, 300)
    ax2.plot((R_0 / 1000.0) * np.cos(theta), (R_0 / 1000.0) * np.sin(theta), "b-", linewidth=2, label="Terre")
    ax2.plot((R_TARGET / 1000.0) * np.cos(theta), (R_TARGET / 1000.0) * np.sin(theta), "r--", alpha=0.5, label="Orbite cible 400 km")

    ligne_orb, = ax2.plot([], [], "k-", linewidth=1.5, label="Trajectoire Soyuz")
    point_orb, = ax2.plot([], [], "ro", markersize=7)
    texte_t2 = ax2.text(0.03, 0.94, "", transform=ax2.transAxes)

    lim = (R_TARGET / 1000.0) + 1200.0
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_aspect("equal")
    ax2.set_xlabel("X [km]")
    ax2.set_ylabel("Y [km]")
    ax2.set_title("Animation 2 : Mise en orbite et rotation autour de la Terre")
    ax2.legend(loc="lower right")
    ax2.grid(True)

    def update_anim2(frame):
        ligne_orb.set_data(pos_orb[:frame + 1, 0], pos_orb[:frame + 1, 1])
        point_orb.set_data([pos_orb[frame, 0]], [pos_orb[frame, 1]])
        texte_t2.set_text(f"Temps : {t_orb_arr[frame] / 60.0:.1f} min | Alt : {h_avec[frame]:.1f} km")
        return ligne_orb, point_orb, texte_t2

    anim2 = FuncAnimation(fig2, update_anim2, frames=range(0, len(t_orb_arr), 25), interval=30, blit=True)
    plt.show()