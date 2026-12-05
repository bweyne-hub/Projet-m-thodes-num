import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

kappa = 0.0034836177811575927  # constante atmospherique [m**2/(K*s**2)]
h_0 = 0.0                        # altitude de depart [m]
T_0 = 288.15                     # temperature au niveau de la mer [K]
rho_0 = 1.225                    # densite de l'air au niveau de la mer [kg/m**3]
R_0 = 6371000.0                  # rayon de la Terre [m]
g = 9.80665                      # pesanteur de reference [m/s**2]
L_B = 0.0065                     # gradient thermique vertical [K/m]
sideral_day = 86164.0905         # jour sideral terrestre [s]
omega = 2 * np.pi / sideral_day  # vitesse angulaire de la Terre [rad/s]
GxM_earth = g * (R_0 ** 2)       # produit G * M_Terre [m**3/s**2]

# Coordonnees de Kourou : 5°14'9.60" N, -52°46'30.00" W
KOUROU_LAT_DEG = 5 + 14 / 60 + 9.6 / 3600
KOUROU_LON_DEG = -(52 + 46 / 60 + 30 / 3600)
KOUROU_LAT_RAD = np.deg2rad(KOUROU_LAT_DEG)
KOUROU_LON_RAD = np.deg2rad(KOUROU_LON_DEG)

TARGET_ALTITUDE = 400000.0              # Altitude orbitale cible [m]
R_TARGET = R_0 + TARGET_ALTITUDE        # Rayon orbital cible [m]
V_ORB_TARGET = float(np.sqrt(GxM_earth / R_TARGET))

OMEGA_VEC = np.array([0.0, 0.0, omega])

class Atmosphere:
    """
    On utilise la formule simplifiee proposee pour la densite de l'atmosphere terrestre:
    
        rho(h) = rho(0) * (T_0 / (T_0 - L_B * h))**(1 - g * kappa / L_B).
        
    Limite : rho(h) = 0 lorsque T_0 - L_B * h <= 0.
    """

    def __init__(self):
        self.exp = 1.0 - (g * kappa) / L_B
        self.h_limit = T_0 / L_B

    def density(self, h):
        denom = T_0 - L_B * h
        if denom <= 0.0:
            return 0.0
        return float(rho_0 * ((T_0 / denom) ** self.exp))


class Etage:
    """
    Parametres d'un etage de la fusee.
    """

    def __init__(self, m_vide, m_fuel, P, C_a, C):
        self.m_vide = m_vide            # masse a vide [kg]
        self.m_fuel = m_fuel            # masse de carburant [kg]
        self.poussee = P                # poussee du moteur [N]
        self.C_a = C_a                  # coefficient aerodynamique [m**2]
        self.fuel_consumption = C       # debit massique de carburant [kg/s]

    def max_burn_time(self):
        """
        Duree maximale de combustion du carburant [s].
        """
        return self.m_fuel / self.fuel_consumption


# ==============================================================================
# 3. SOLVEUR NUMERIQUE RK4 (forme demandee)
# ==============================================================================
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
        pas = min(h, x_max - x)
        if pas <= 1e-9:
            break
        y = y + pas * derivatives_rk_4(derivatives, x, y, pas)
        x = x + pas
        X.append(x)
        Y.append(y)
    return np.array(X), np.array(Y)


def etat_initial():
    """
    Retourne le vecteur d'etat initial [x, y, z, vx, vy, vz] a Kourou. 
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
    Retourne les parametres des 4 etages de la fusee :
    - soit avec les valeurs initiales des consignes
    - soit avec les valeurs legerement ajustees pour simplifier la mise en orbite
    """
    if not utiliser_parametres_ajustes:
        # Parametres exacts de la feuille de consignes
        booster = Etage(m_vide=3500.0, m_fuel=40000.0, P=1000000.0, C_a=2.82, C=333.33)
        etage2 = Etage(m_vide=6500.0, m_fuel=105000.0, P=1000000.0, C_a=3.42, C=350.0)
        etage3 = Etage(m_vide=2250.0, m_fuel=25200.0, P=300000.0, C_a=2.78, C=105.0)
    else:
        # Parametres ajustes (+10% poussee boosters, +7t carburant etage 2,
        # poussee etage 3 augmentee a 420 kN a impulsion specifique constante)
        booster = Etage(m_vide=3500.0, m_fuel=40000.0, P=1100000.0, C_a=2.82, C=333.33)
        etage2 = Etage(m_vide=6500.0, m_fuel=112000.0, P=1000000.0, C_a=3.42, C=350.0)
        etage3 = Etage(m_vide=2250.0, m_fuel=25200.0, P=420000.0, C_a=2.78, C=147.0)

    soyuz = Etage(m_vide=5000.0, m_fuel=0.0, P=0.0, C_a=2.86, C=0.0)
    return booster, etage2, etage3, soyuz


# ==============================================================================
# 5. SIMULATION DE LA RETOMBÉE D'UN ÉTAGE DÉTACHÉ (DÉBRIS)
# ==============================================================================
def simuler_chute_etage(t_sep, etat_sep, masse_vide, ca_etage, dt=1.0, t_max=1500.0):
    """
    Integre la chute balistique d'un etage apres sa separation jusqu'au sol (h = 0).
    """
    atmo = Atmosphere()

    def derivatives_debris(t_local, etat):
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
            a_aero = -0.5 * rho * ca_etage * v_rel_norm * v_rel / masse_vide
        else:
            a_aero = np.zeros(3)

        return np.concatenate([vel, a_grav + a_aero])

    t_vals = [t_sep]
    y_vals = [etat_sep.copy()]
    t_curr = t_sep
    y_curr = etat_sep.copy()

    while t_curr < t_max:
        _, Y_step = rk_4(derivatives_debris, t_curr, y_curr, t_curr + dt, dt)
        y_curr = Y_step[-1]
        t_curr += dt
        t_vals.append(t_curr)
        y_vals.append(y_curr)

        if np.linalg.norm(y_curr[:3]) - R_0 <= 0.0:
            break

    return np.array(t_vals), np.array(y_vals)


# ==============================================================================
# 6. SIMULATION COMPLETE : ASCENSION + ORDINATEUR DE BORD (OBC)
# ==============================================================================
def simuler_vol_complet(
    utiliser_parametres_ajustes=True,
    activer_ordinateur_bord=True,
    t_turn=22.0,
    t_horiz=290.0,
    dt=1.0,
    t_max=11500.0,  # ~2 revolutions completes autour de la Terre
):
    """
    Simule le lancement complet :
    1. Ascension avec gravity turn (Phase 2) et separation des etages.
    2. Coupure moteur principale a l'approche de l'orbite circulaire.
    3. Activation de l'ordinateur de bord (OBC) pour stabiliser l'orbite a 400 km.
    4. Calcul de l'acceleration ressentie par les cosmonautes et chute des etages.
    """
    atmo = Atmosphere()
    booster, etage2, etage3, soyuz = configurer_fusee(utiliser_parametres_ajustes)

    t_fin_b = booster.max_burn_time()
    t_fin_2 = etage2.max_burn_time()
    t_fin_3 = etage3.max_burn_time()

    t_curr = 0.0
    y_curr = etat_initial()

    moteur_principal_coupe = False
    etat_sep_boosters = None
    etat_sep_etage2 = None

    liste_t = []
    liste_y = []
    liste_h = []
    liste_v_rad = []
    liste_v_tang = []
    liste_acc_g = []
    liste_obc_actif = []

    while t_curr <= t_max:
        pos = y_curr[:3]
        vel = y_curr[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        # Repere local radial / tangentiel
        e_r = pos / r
        v_rad = float(np.dot(vel, e_r))
        v_tang_vec = vel - v_rad * e_r
        v_tang = float(np.linalg.norm(v_tang_vec))
        e_t = v_tang_vec / v_tang if v_tang > 0.0 else np.zeros(3)

        # Enregistrement des instants de separation pour animer la chute des debris
        if etat_sep_boosters is None and t_curr >= t_fin_b:
            etat_sep_boosters = (t_curr, y_curr.copy())

        if etat_sep_etage2 is None and t_curr >= t_fin_2:
            etat_sep_etage2 = (t_curr, y_curr.copy())

        # Calcul des masses et C_A des etages encore attaches
        fuel_b = max(0.0, booster.m_fuel - booster.fuel_consumption * min(t_curr, t_fin_b))
        fuel_2 = max(0.0, etage2.m_fuel - etage2.fuel_consumption * min(t_curr, t_fin_2))
        fuel_3 = max(0.0, etage3.m_fuel - etage3.fuel_consumption * max(0.0, min(t_curr - t_fin_2, t_fin_3)))

        masse_tot = soyuz.m_vide
        ca_tot = soyuz.C_a

        if t_curr < t_fin_b:
            masse_tot += 4 * (booster.m_vide + fuel_b)
            ca_tot += 4 * booster.C_a

        if t_curr < t_fin_2:
            masse_tot += etage2.m_vide + fuel_2
            ca_tot += etage2.C_a

        if t_curr < t_fin_2 + t_fin_3:
            masse_tot += etage3.m_vide + fuel_3
            ca_tot += etage3.C_a

        # Condition de coupure de la propulsion principale
        if not moteur_principal_coupe:
            if h >= TARGET_ALTITUDE - 2000.0 and v_tang >= V_ORB_TARGET - 15.0:
                moteur_principal_coupe = True

        # Determination de la force de poussee instantanee
        poussee_vec = np.zeros(3)
        obc_en_marche = 0.0

        if not moteur_principal_coupe:
            # --- PHASE D'ASCENSION PROPULSÉE ---
            poussee_tot = 0.0
            if t_curr < t_fin_b:
                poussee_tot += 4 * booster.poussee
            if t_curr < t_fin_2:
                poussee_tot += etage2.poussee
            if t_fin_2 <= t_curr < t_fin_2 + t_fin_3:
                poussee_tot += etage3.poussee

            # Loi d'inclinaison (gravity turn)
            if t_curr < t_turn:
                alpha = 0.0
            elif t_curr < t_horiz:
                alpha = (np.pi / 2.0) * (t_curr - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t
            poussee_vec = poussee_tot * u_poussee

        elif activer_ordinateur_bord and h > 150000.0:
            # --- ORDINATEUR DE BORD EN ORBITE ---
            # Correction proportionnelle-derivee sur le rayon, la vitesse radiale et tangentielle
            erreur_r = r - R_TARGET
            erreur_vt = v_tang - V_ORB_TARGET

            # Zone morte pour ne pas allumer les propulseurs inutilement
            if abs(erreur_r) > 250.0 or abs(v_rad) > 1.5 or abs(erreur_vt) > 1.5:
                Kp = 1.2e-4
                Kd = 2.5e-2
                Kv = 3.0e-2

                a_corr_r = -Kp * erreur_r - Kd * v_rad
                a_corr_t = -Kv * erreur_vt

                f_corr = masse_tot * (a_corr_r * e_r + a_corr_t * e_t)
                # Saturation a la poussee des moteurs de controle d'attitude de Soyouz (15 kN)
                norme_f = np.linalg.norm(f_corr)
                if norme_f > 15000.0:
                    f_corr = f_corr * (15000.0 / norme_f)
                poussee_vec = f_corr
                obc_en_marche = 1.0

        # Calcul de l'acceleration ressentie par les cosmonautes (en g)
        v_air = np.cross(OMEGA_VEC, pos)
        v_rel = vel - v_air
        rho = atmo.density(h)
        f_aero = -0.5 * rho * ca_tot * np.linalg.norm(v_rel) * v_rel
        acc_cosmo_g = np.linalg.norm(poussee_vec + f_aero) / (masse_tot * g)

        # Sauvegarde des grandeurs
        liste_t.append(t_curr)
        liste_y.append(y_curr.copy())
        liste_h.append(h)
        liste_v_rad.append(v_rad)
        liste_v_tang.append(v_tang)
        liste_acc_g.append(acc_cosmo_g)
        liste_obc_actif.append(obc_en_marche)

        # Arret si la fusee s'ecrase
        if t_curr > 10.0 and h < 0.0:
            break

        # Definition de la fonction derivatives(x, y) pour rk_4 sur ce pas de temps
        def derivatives_pas(t_local, etat_local):
            p = etat_local[:3]
            v = etat_local[3:]
            r_loc = np.linalg.norm(p)
            h_loc = r_loc - R_0

            a_g = -(GxM_earth / (r_loc ** 3)) * p

            v_r_air = v - np.cross(OMEGA_VEC, p)
            v_r_norm = np.linalg.norm(v_r_air)
            rho_loc = atmo.density(h_loc)
            if rho_loc > 0.0 and v_r_norm > 0.0:
                a_a = -0.5 * rho_loc * ca_tot * v_r_norm * v_r_air / masse_tot
            else:
                a_a = np.zeros(3)

            a_p = poussee_vec / masse_tot
            return np.concatenate([v, a_g + a_a + a_p])

        # Avancement d'un pas dt avec rk_4
        _, Y_step = rk_4(derivatives_pas, t_curr, y_curr, t_curr + dt, dt)
        y_curr = Y_step[-1]
        t_curr += dt

    # Simulation de la chute des etages detaches
    chute_boosters = None
    if etat_sep_boosters is not None:
        chute_boosters = simuler_chute_etage(
            etat_sep_boosters[0], etat_sep_boosters[1], booster.m_vide, booster.C_a, dt=2.0
        )

    chute_etage2 = None
    if etat_sep_etage2 is not None:
        chute_etage2 = simuler_chute_etage(
            etat_sep_etage2[0], etat_sep_etage2[1], etage2.m_vide, etage2.C_a, dt=2.0
        )

    return {
        "t": np.array(liste_t),
        "y": np.array(liste_y),
        "h": np.array(liste_h),
        "v_rad": np.array(liste_v_rad),
        "v_tang": np.array(liste_v_tang),
        "acc_g": np.array(liste_acc_g),
        "obc_actif": np.array(liste_obc_actif),
        "t_sep_b": t_fin_b,
        "t_sep_2": t_fin_2,
        "chute_boosters": chute_boosters,
        "chute_etage2": chute_etage2,
    }


# ==============================================================================
# 7. ANIMATION 1 : DÉCOLLAGE ET CHUTE DES ÉTAGES DANS LE PLAN LOCAL
# ==============================================================================
def animer_decollage_et_separation(res):
    """
    Animation 1 : montre le decollage de la fusee et la separation/chute des etages
    dans un plan fixe par rapport a la zone de lancement (distance au sol, altitude).
    """
    t = res["t"]
    pos = res["y"][:, :3]
    h = res["h"]

    # Vecteurs unitaires fixes lies a la zone de lancement a t = 0
    pos_0 = pos[0]
    e_up = pos_0 / np.linalg.norm(pos_0)  # Verticale du pas de tir
    e_est = np.cross(OMEGA_VEC, pos_0)
    e_est = e_est / np.linalg.norm(e_est)  # Direction Est locale

    def projeter_plan_local(positions):
        dist_est = np.dot(positions - pos_0, e_est) / 1000.0
        alt_km = (np.linalg.norm(positions, axis=1) - R_0) / 1000.0
        return dist_est, alt_km

    x_fusee, y_fusee = projeter_plan_local(pos)

    # Projection des trajectoires des debris (boosters et etage 2)
    t_b, y_b = res["chute_boosters"]
    xb, yb = projeter_plan_local(y_b[:, :3])

    t_2, y_2 = res["chute_etage2"]
    x2, y2 = projeter_plan_local(y_2[:, :3])

    # On anime les 700 premieres secondes du vol (ascension + retombee des etages)
    idx_fin = np.searchsorted(t, 700.0)
    pas_anim = 3

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color="green", linewidth=2, label="Sol (Kourou)")
    ax.set_xlim(-50, max(np.max(x_fusee[:idx_fin]), np.max(x2)) + 50)
    ax.set_ylim(-10, 450)
    ax.set_xlabel("Distance horizontale vers l'Est [km]")
    ax.set_ylabel("Altitude [km]")
    ax.set_title("Animation 1 : Decollage et separation/chute des etages")
    ax.grid(True)

    ligne_fusee, = ax.plot([], [], "b-", linewidth=2, label="Fusee Soyouz")
    point_fusee, = ax.plot([], [], "bo", markersize=6)
    ligne_boosters, = ax.plot([], [], "r--", linewidth=1.2, label="Boosters largues")
    point_boosters, = ax.plot([], [], "rx", markersize=6)
    ligne_etage2, = ax.plot([], [], "m--", linewidth=1.2, label="2e etage largue")
    point_etage2, = ax.plot([], [], "m^", markersize=6)
    texte_temps = ax.text(0.03, 0.92, "", transform=ax.transAxes, fontweight="bold")
    ax.legend(loc="upper right")

    frames = range(0, idx_fin, pas_anim)

    def update(frame):
        t_actuel = t[frame]
        ligne_fusee.set_data(x_fusee[:frame + 1], y_fusee[:frame + 1])
        point_fusee.set_data([x_fusee[frame]], [y_fusee[frame]])

        # Affichage des boosters apres leur separation
        if t_actuel >= res["t_sep_b"]:
            ib = np.searchsorted(t_b, t_actuel)
            ib = min(ib, len(t_b) - 1)
            ligne_boosters.set_data(xb[:ib + 1], yb[:ib + 1])
            point_boosters.set_data([xb[ib]], [yb[ib]])

        # Affichage du 2e etage apres sa separation
        if t_actuel >= res["t_sep_2"]:
            i2 = np.searchsorted(t_2, t_actuel)
            i2 = min(i2, len(t_2) - 1)
            ligne_etage2.set_data(x2[:i2 + 1], y2[:i2 + 1])
            point_etage2.set_data([x2[i2]], [y2[i2]])

        texte_temps.set_text(f"t = {t_actuel:.0f} s | h = {h[frame]/1000:.1f} km")
        return ligne_fusee, point_fusee, ligne_boosters, point_boosters, ligne_etage2, point_etage2, texte_temps

    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
    plt.tight_layout()
    plt.show()
    return anim


# ==============================================================================
# 8. ANIMATION 2 : TRAJECTOIRE AUTOUR DE LA TERRE
# ==============================================================================
def animer_orbite_terre(res):
    """
    Animation 2 : montre la trajectoire complete de la fusee autour de la Terre
    dans le plan equatorial (X, Y).
    """
    t = res["t"]
    x_km = res["y"][:, 0] / 1000.0
    y_km = res["y"][:, 1] / 1000.0
    h_km = res["h"] / 1000.0

    theta = np.linspace(0, 2 * np.pi, 300)
    x_terre = (R_0 / 1000.0) * np.cos(theta)
    y_terre = (R_0 / 1000.0) * np.sin(theta)
    x_cible = (R_TARGET / 1000.0) * np.cos(theta)
    y_cible = (R_TARGET / 1000.0) * np.sin(theta)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.fill(x_terre, y_terre, color="skyblue", alpha=0.6, label="Terre")
    ax.plot(x_terre, y_terre, "b-", linewidth=1.5)
    ax.plot(x_cible, y_cible, "r--", linewidth=1.0, label="Orbite cible 400 km")

    ligne_traj, = ax.plot([], [], "k-", linewidth=1.5, label="Trajectoire Soyouz")
    point_caps, = ax.plot([], [], "ro", markersize=6, label="Capsule Soyouz")
    texte_info = ax.text(0.03, 0.94, "", transform=ax.transAxes, fontweight="bold")

    ax.set_aspect("equal")
    ax.set_xlim(-8000, 8000)
    ax.set_ylim(-8000, 8000)
    ax.set_xlabel("X geocentrique [km]")
    ax.set_ylabel("Y geocentrique [km]")
    ax.set_title("Animation 2 : Mise en orbite autour de la Terre")
    ax.legend(loc="lower right")
    ax.grid(True)

    pas_anim = 25
    frames = range(0, len(t), pas_anim)

    def update(frame):
        ligne_traj.set_data(x_km[:frame + 1], y_km[:frame + 1])
        point_caps.set_data([x_km[frame]], [y_km[frame]])
        texte_info.set_text(f"t = {t[frame]/60:.1f} min | Altitude = {h_km[frame]:.1f} km")
        return ligne_traj, point_caps, texte_info

    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
    plt.tight_layout()
    plt.show()
    return anim


# ==============================================================================
# 9. PROGRAMME PRINCIPAL : TESTS, COMPARAISON ET GRAPHIQUES
# ==============================================================================
if __name__ == "__main__":
    # --- Test A : Comparaison entre parametres initiaux et parametres ajustes ---
    print("=== TEST 1 : Parametres initiaux de l'enonce ===")
    res_init = simuler_vol_complet(utiliser_parametres_ajustes=False, activer_ordinateur_bord=False, dt=1.0, t_max=5600.0)
    print(f"Altitude maximale atteinte : {np.max(res_init['h'])/1000:.1f} km")
    print(f"Altitude finale a t = {res_init['t'][-1]:.0f} s : {res_init['h'][-1]/1000:.1f} km")

    print("\n=== TEST 2 : Parametres ajustes + Ordinateur de bord (OBC) ===")
    res_sans_obc = simuler_vol_complet(utiliser_parametres_ajustes=True, activer_ordinateur_bord=False, dt=1.0, t_max=11500.0)
    res_avec_obc = simuler_vol_complet(utiliser_parametres_ajustes=True, activer_ordinateur_bord=True, dt=1.0, t_max=11500.0)

    masque_orb = res_avec_obc["t"] > 600.0
    print(f"Sans OBC -> Altitude min/max en orbite : {np.min(res_sans_obc['h'][masque_orb])/1000:.1f} km / {np.max(res_sans_obc['h'][masque_orb])/1000:.1f} km")
    print(f"Avec OBC -> Altitude min/max en orbite : {np.min(res_avec_obc['h'][masque_orb])/1000:.1f} km / {np.max(res_avec_obc['h'][masque_orb])/1000:.1f} km")
    print(f"Vitesse tangentielle moyenne en orbite : {np.mean(res_avec_obc['v_tang'][masque_orb]):.1f} m/s (cible : {V_ORB_TARGET:.1f} m/s)")
    print(f"Acceleration maximale subie par les cosmonautes : {np.max(res_avec_obc['acc_g']):.2f} g")

    # --- Graphiques d'analyse (stabilite orbitale + facteur de charge) ---
    fig, axs = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    axs[0].plot(res_sans_obc["t"] / 60.0, res_sans_obc["h"] / 1000.0, "--", label="Sans ordinateur de bord")
    axs[0].plot(res_avec_obc["t"] / 60.0, res_avec_obc["h"] / 1000.0, "-", label="Avec ordinateur de bord (OBC)")
    axs[0].axhline(400.0, color="r", linestyle=":", label="Orbite cible (400 km)")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Stabilite de l'orbite et effet de l'ordinateur de bord")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res_avec_obc["t"] / 60.0, res_avec_obc["v_tang"], label="Vitesse tangentielle")
    axs[1].plot(res_avec_obc["t"] / 60.0, res_avec_obc["v_rad"], label="Vitesse radiale")
    axs[1].axhline(V_ORB_TARGET, color="g", linestyle=":", label="Vitesse orbitale cible")
    axs[1].set_ylabel("Vitesse [m/s]")
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(res_avec_obc["t"] / 60.0, res_avec_obc["acc_g"], color="orange", label="Acceleration ressentie [g]")
    axs[2].set_ylabel("Facteur de charge [g]")
    axs[2].set_xlabel("Temps de vol [min]")
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()

    # --- Lancement des deux animations demandees ---
    anim1 = animer_decollage_et_separation(res_avec_obc)
    anim2 = animer_orbite_terre(res_avec_obc)