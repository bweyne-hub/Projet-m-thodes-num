"""
Simulation de la Phase 2 :
- Basculement progressif de la poussee ("gravity turn") entre la verticale locale e_r
  et la tangente e_t afin d'atteindre v_orb = sqrt(GM / r) a 400 km.
"""

import numpy as np
from initiation import R_0, GM, V_ORB_CIBLE, OMEGA_VEC, Atmosphere, rk_4, etat_initial_kourou, configurer_fusee


def simuler_phase2(t_turn=6.0612, t_horiz=268.6818, dt=0.5, t_max=5600.0, utiliser_parametres_ajustes=True):
    """
    Simule la mise en orbite avec "gravity turn" :
    - 0 <= t < t_turn       : poussee radiale (alpha = 0)
    - t_turn <= t < t_horiz : inclinaison progressive de 0 a pi/2
    - t >= t_horiz          : poussee tangentielle (alpha = pi/2)
    
    on a choisi des valeurs pour t_turn et t_horiz pour optimiser la tendance vers la bonne trajectoire. Detail dans le rapport
    """
    atm = Atmosphere()
    booster, etage2, etage3, soyuz = configurer_fusee(utiliser_parametres_ajustes)

    t_fin_b = booster.max_burn_time()
    t_fin_2 = etage2.max_burn_time()
    t_fin_3 = etage3.max_burn_time()

    instants = sorted(list(set([0.0, t_max] + [t for t in [t_turn, t_horiz, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < t_max])))

    liste_t = []        # liste contenant tous les instants t
    liste_y = []           # liste contenant tous les vecteurs etat de la fusee
    y_actuel = etat_initial_kourou()   # vecteur etat actuel de la fusee (au debut = etat_initial_kourou)
    moteur_coupe = False        # on coupera les moteurs lorsque V_ORB_CIBLE et ALTITUDE_CIBLE seront atteintes

    for i in range(len(instants) - 1):
        t_debut = instants[i]
        t_fin = instants[i + 1]

        pos_d = y_actuel[:3]
        vel_d = y_actuel[3:]
        r_d = np.linalg.norm(pos_d)
        h_d = r_d - R_0
        e_r_d = pos_d / r_d
        vr_d = np.dot(vel_d, e_r_d)
        vt_d = np.linalg.norm(vel_d - vr_d * e_r_d)

        # Coupure automatique des moteurs quand l'altitude et la vitesse orbitale sont atteintes
        if h_d >= 400000.0 and vt_d >= np.sqrt(GM / r_d):
            moteur_coupe = True

        boosters_actifs = (not moteur_coupe) and (t_debut < t_fin_b)
        etage2_actif = (not moteur_coupe) and (t_debut < t_fin_2)
        etage3_actif = (not moteur_coupe) and (t_debut >= t_fin_2) and (t_debut < t_fin_2 + t_fin_3)

        fuel_b = max(0.0, booster.m_fuel - booster.fuel_debit * min(t_debut, t_fin_b))
        fuel_2 = max(0.0, etage2.m_fuel - etage2.fuel_debit * min(t_debut, t_fin_2))
        fuel_3 = max(0.0, etage3.m_fuel - etage3.fuel_debit * max(0.0, min(t_debut - t_fin_2, t_fin_3)))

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
                debit_tot += 4 * booster.fuel_debit
            if etage2_actif:
                poussee_tot += etage2.poussee
                debit_tot += etage2.fuel_debit
            if etage3_actif:
                poussee_tot += etage3.poussee
                debit_tot += etage3.fuel_debit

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

            # inclinaison alpha(t), on a choisi une loi lineaire a partir de l'instant t_turn jusqu'a t_horiz
            if t_local < t_turn:
                alpha = 0.0
            elif t_local < t_horiz:
                alpha = (np.pi / 2.0) * (t_local - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t
            m_t = max(soyuz.m_vide, masse_tot - debit_tot * (t_local - t_debut))

            a_grav = -(GM / (r ** 3)) * pos

            v_air = np.cross(OMEGA_VEC, pos)
            v_rel = vel - v_air
            v_rel_norm = np.linalg.norm(v_rel)
            rho = atm.density(h)
            if rho > 0.0 and v_rel_norm > 0.0:
                a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / m_t
            else:
                a_aero = np.zeros(3)

            a_poussee = (poussee_tot / m_t) * u_poussee
            return np.concatenate([vel, a_grav + a_aero + a_poussee])

        X_seg, Y_seg = rk_4(derivatives, t_debut, y_actuel, t_fin, dt)

        if len(liste_t) > 0:
            X_seg = X_seg[1:]
            Y_seg = Y_seg[1:]

        liste_t.extend(X_seg)
        liste_y.extend(Y_seg)
        y_actuel = Y_seg[-1]

        if t_fin > 5.0 and (np.linalg.norm(y_actuel[:3]) - R_0) < 0.0:
            break

    # met sous forme np.array les listes liste_t, liste_y
    t_arr = np.array(liste_t)
    y_arr = np.array(liste_y)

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

    return {"t": t_arr, "y": y_arr, "h": h_arr, "v_rad": v_rad_arr, "v_tang": v_tang_arr}


if __name__ == "__main__":
    resultat = simuler_phase2(utiliser_parametres_ajustes=True)
    masque_orb = resultat["t"] > 600.0
    if np.any(masque_orb):
        print(f"Altitudes min / max : {np.min(resultat["h"][masque_orb])/1000:.1f} [km] / {np.max(resultat["h"][masque_orb])/1000:.1f} [km]")
        print(f"Vitesse tangentielle moyenne : {np.mean(resultat["v_tang"][masque_orb]):.1f} [m/s] (cible : {V_ORB_CIBLE:.1f} [m/s])")
