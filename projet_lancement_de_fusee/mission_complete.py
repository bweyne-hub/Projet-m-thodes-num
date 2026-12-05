"""
mission_complete.py
-------------------
Simulation complete du vol spatial :
1. Ascension avec gravity turn et separation successive des etages
2. Calcul de la trajectoire balistique de retombee des etages largues (debris)
3. Ordinateur de bord (OBC) pour stabiliser l'orbite circulaire autour de 400 km
4. Calcul de l'acceleration subie par les cosmonautes (en g)
"""

import numpy as np
from initiation import (
    R_0, g, GxM_earth, TARGET_ALTITUDE, R_TARGET, V_ORB_TARGET, OMEGA_VEC,
    Atmosphere, rk_4, etat_initial_kourou, configurer_fusee
)


def simuler_chute_etage(t_sep, etat_sep, masse_vide, ca_etage, dt=2.0, t_max=1500.0):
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


def simuler_mission_complete(
    utiliser_parametres_ajustes=True,
    activer_ordinateur_bord=True,
    t_turn=22.0,
    t_horiz=290.0,
    dt=1.0,
    t_max=11500.0,
):
    """
    Simule la mission complete :
    - Ascension propulsee + separation des etages
    - Mise en orbite et correction par ordinateur de bord (OBC)
    - Calcul de l'acceleration ressentie par les cosmonautes
    - Simulation de la retombee des boosters et du 2e etage
    """
    atmo = Atmosphere()
    booster, etage2, etage3, soyuz = configurer_fusee(utiliser_parametres_ajustes)

    t_fin_b = booster.max_burn_time()
    t_fin_2 = etage2.max_burn_time()
    t_fin_3 = etage3.max_burn_time()

    t_curr = 0.0
    y_curr = etat_initial_kourou()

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

        # Sauvegarde de l'etat au moment du largage des etages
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

        # Coupure de la propulsion principale une fois l'orbite atteinte
        if not moteur_principal_coupe:
            if h >= TARGET_ALTITUDE - 2000.0 and v_tang >= V_ORB_TARGET - 15.0:
                moteur_principal_coupe = True

        # Determination de la force de poussee instantanee
        poussee_vec = np.zeros(3)
        obc_en_marche = 0.0

        if not moteur_principal_coupe:
            # --- PHASE D'ASCENSION ---
            poussee_tot = 0.0
            if t_curr < t_fin_b:
                poussee_tot += 4 * booster.poussee
            if t_curr < t_fin_2:
                poussee_tot += etage2.poussee
            if t_fin_2 <= t_curr < t_fin_2 + t_fin_3:
                poussee_tot += etage3.poussee

            if t_curr < t_turn:
                alpha = 0.0
            elif t_curr < t_horiz:
                alpha = (np.pi / 2.0) * (t_curr - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t
            poussee_vec = poussee_tot * u_poussee

        elif activer_ordinateur_bord and h > 150000.0:
            # --- ORDINATEUR DE BORD (OBC) EN ORBITE ---
            erreur_r = r - R_TARGET
            erreur_vt = v_tang - V_ORB_TARGET

            if abs(erreur_r) > 250.0 or abs(v_rad) > 1.5 or abs(erreur_vt) > 1.5:
                Kp = 1.2e-4
                Kd = 2.5e-2
                Kv = 3.0e-2

                a_corr_r = -Kp * erreur_r - Kd * v_rad
                a_corr_t = -Kv * erreur_vt

                f_corr = masse_tot * (a_corr_r * e_r + a_corr_t * e_t)
                norme_f = np.linalg.norm(f_corr)
                if norme_f > 15000.0:
                    f_corr = f_corr * (15000.0 / norme_f)
                poussee_vec = f_corr
                obc_en_marche = 1.0

        # Acceleration ressentie par les cosmonautes (en g)
        v_air = np.cross(OMEGA_VEC, pos)
        v_rel = vel - v_air
        rho = atmo.density(h)
        f_aero = -0.5 * rho * ca_tot * np.linalg.norm(v_rel) * v_rel
        acc_cosmo_g = np.linalg.norm(poussee_vec + f_aero) / (masse_tot * g)

        # Sauvegarde
        liste_t.append(t_curr)
        liste_y.append(y_curr.copy())
        liste_h.append(h)
        liste_v_rad.append(v_rad)
        liste_v_tang.append(v_tang)
        liste_acc_g.append(acc_cosmo_g)
        liste_obc_actif.append(obc_en_marche)

        if t_curr > 10.0 and h < 0.0:
            break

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

        _, Y_step = rk_4(derivatives_pas, t_curr, y_curr, t_curr + dt, dt)
        y_curr = Y_step[-1]
        t_curr += dt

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


if __name__ == "__main__":
    res = simuler_mission_complete(utiliser_parametres_ajustes=True, activer_ordinateur_bord=True)
    masque_orb = res["t"] > 600.0
    print(f"[Mission] Altitude min / max en orbite : {np.min(res['h'][masque_orb])/1000:.1f} km / {np.max(res['h'][masque_orb])/1000:.1f} km")
    print(f"[Mission] Acceleration max cosmonautes : {np.max(res['acc_g']):.2f} g")
