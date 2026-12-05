"""
phase2.py
---------
Simulation de la Phase 2 :
- Basculement progressif de la poussee ("gravity turn") entre la verticale locale e_r
  et l'horizontale prograde e_t afin d'atteindre v_orb = sqrt(GM / r) a 400 km.
"""

import numpy as np
from initiation import (
    R_0, GxM_earth, V_ORB_TARGET, OMEGA_VEC,
    Atmosphere, rk_4, etat_initial_kourou, configurer_fusee
)


def simuler_phase2(
    t_turn=22.0,
    t_horiz=290.0,
    dt=1.0,
    t_max=5600.0,
    utiliser_parametres_ajustes=True
):
    """
    Simule la mise en orbite avec basculement progressif de la poussee :
    - 0 <= t < t_turn       : poussee verticale (alpha = 0)
    - t_turn <= t < t_horiz : inclinaison progressive de 0 a pi/2
    - t >= t_horiz          : poussee horizontale prograde (alpha = pi/2)
    """
    atmo = Atmosphere()
    booster, etage2, etage3, soyuz = configurer_fusee(utiliser_parametres_ajustes)

    t_fin_b = booster.max_burn_time()
    t_fin_2 = etage2.max_burn_time()
    t_fin_3 = etage3.max_burn_time()

    instants = sorted(list(set(
        [0.0, t_max]
        + [t for t in [t_turn, t_horiz, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < t_max]
    )))

    t_all = []
    y_all = []
    y_courant = etat_initial_kourou()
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

        # Coupure automatique des moteurs quand l'altitude et la vitesse orbitale sont atteintes
        if h_d >= 380000.0 and vt_d >= np.sqrt(GxM_earth / r_d):
            moteur_coupe = True

        boosters_actifs = (not moteur_coupe) and (t_debut < t_fin_b)
        etage2_actif = (not moteur_coupe) and (t_debut < t_fin_2)
        etage3_actif = (not moteur_coupe) and (t_debut >= t_fin_2) and (t_debut < t_fin_2 + t_fin_3)

        fuel_b = max(0.0, booster.m_fuel - booster.fuel_consumption * min(t_debut, t_fin_b))
        fuel_2 = max(0.0, etage2.m_fuel - etage2.fuel_consumption * min(t_debut, t_fin_2))
        fuel_3 = max(0.0, etage3.m_fuel - etage3.fuel_consumption * max(0.0, min(t_debut - t_fin_2, t_fin_3)))

        masse_tot = soyuz.m_vide
        ca_tot = soyuz.C_a

        if t_debut <= t_fin_b:
            masse_tot += 4 * (booster.m_vide + fuel_b)
            ca_tot += 4 * booster.C_a

        if t_debut <= t_fin_2:
            masse_tot += etage2.m_vide + fuel_2
            ca_tot += etage2.C_a

        if t_debut <= t_fin_2 + t_fin_3:
            masse_tot += etage3.m_vide + fuel_3
            ca_tot += etage3.C_a

        debit_tot = 0.0
        poussee_tot = 0.0
        if not moteur_coupe:
            if boosters_actifs:
                poussee_tot += 4 * booster.poussee
                debit_tot += 4 * booster.fuel_consumption
            if etage2_actif:
                poussee_tot += etage2.poussee
                debit_tot += etage2.fuel_consumption
            if etage3_actif:
                poussee_tot += etage3.poussee
                debit_tot += etage3.fuel_consumption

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

            # Loi d'inclinaison alpha(t)
            if t_local < t_turn:
                alpha = 0.0
            elif t_local < t_horiz:
                alpha = (np.pi / 2.0) * (t_local - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t
            m_t = max(soyuz.m_vide, masse_tot - debit_tot * (t_local - t_debut))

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

        X_seg, Y_seg = rk_4(derivatives, t_debut, y_courant, t_fin, dt)

        if len(t_all) > 0:
            X_seg = X_seg[1:]
            Y_seg = Y_seg[1:]

        t_all.extend(X_seg)
        y_all.extend(Y_seg)
        y_courant = Y_seg[-1]

        if t_fin > 5.0 and (np.linalg.norm(y_courant[:3]) - R_0) < 0.0:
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
        "y": y_arr,
        "h": h_arr,
        "v_rad": v_rad_arr,
        "v_tang": v_tang_arr,
    }


if __name__ == "__main__":
    res = simuler_phase2(utiliser_parametres_ajustes=True)
    masque_orb = res["t"] > 600.0
    if np.any(masque_orb):
        print(f"[Phase 2] Altitude min / max : {np.min(res['h'][masque_orb])/1000:.1f} km / {np.max(res['h'][masque_orb])/1000:.1f} km")
        print(f"[Phase 2] Vitesse tangentielle moyenne : {np.mean(res['v_tang'][masque_orb]):.1f} m/s (cible : {V_ORB_TARGET:.1f} m/s)")
