"""
Simulation de la Phase 1 :
- tir purement radial (poussee alignee selon e_r)
- Recherche de la duree d'acceleration maximale permettant
  d'atteindre une vitesse radiale nulle (dr/dt = 0) a 400 km d'altitude.
"""

import numpy as np
from initiation import R_0, g, GxM, ALTITUDE_CIBLE, OMEGA_VEC, Atmosphere, rk_4, etat_initial_kourou, configurer_fusee

def simuler_phase1(duree_poussee, dt=0.5, t_max=900.0, utiliser_parametres_ajustes=False):
    """
    Simule un tir purement radial avec coupure des moteurs a t = duree_poussee.
    Retourne un dictionnaire contenant les tableaux de temps, altitude, vitesses
    et les grandeurs a l'apogee.
    """
    atm = Atmosphere()
    booster, etage2, etage3, module = configurer_fusee(utiliser_parametres_ajustes)

    t_fin_b = booster.max_burn_time()
    t_fin_2 = etage2.max_burn_time()
    t_fin_3 = etage3.max_burn_time()

    # Decoupage aux instants d'allumage, separation et coupure
    instants = sorted(list(set([0.0, t_max] + [t for t in [duree_poussee, t_fin_b, t_fin_2, t_fin_2 + t_fin_3] if 0.0 < t < t_max])))

    liste_t = []                          # liste contenant tous les instants t
    liste_y = []                          # liste contenant tous les vecteurs etat de la fusee
    y_actuel = etat_initial_kourou()    # vecteur etat actuel de la fusee (au debut = etat_initial_kourou)

    for i in range(len(instants) - 1):
        t_debut = instants[i]
        t_fin = instants[i + 1]

        # definit quels elements sont encore actifs (booleen)
        boosters_actifs = (t_debut < t_fin_b)
        etage2_actif = (t_debut < t_fin_2)
        etage3_actif = (t_debut >= t_fin_2) and (t_debut < t_fin_2 + t_fin_3)

        fuel_b = max(0.0, booster.m_fuel - booster.fuel_consumption * min(t_debut, t_fin_b))
        fuel_2 = max(0.0, etage2.m_fuel - etage2.fuel_consumption * min(t_debut, t_fin_2))
        fuel_3 = max(0.0, etage3.m_fuel - etage3.fuel_consumption * max(0.0, min(t_debut - t_fin_2, t_fin_3)))

        # Masse totale et coefficient C_A des elements encore attaches
        masse_tot = module.m_vide
        ca_tot = module.C_a

        if t_debut <= t_fin_b:
            masse_tot += 4 * (booster.m_vide + fuel_b)
            ca_tot += 4 * booster.C_a

        if t_debut <= t_fin_2:
            masse_tot += etage2.m_vide + fuel_2
            ca_tot += etage2.C_a

        if t_debut <= t_fin_2 + t_fin_3:
            masse_tot += etage3.m_vide + fuel_3
            ca_tot += etage3.C_a

        # debit de carburant et poussee des elements actifs
        debit_tot = 0.0
        poussee_tot = 0.0
        if t_debut < duree_poussee:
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
            h = r - R_0     # altitude
            e_r = pos / r # vecteur unitaire vertical local

            # masse a l'instant t_local
            m_t = max(module.m_vide, masse_tot - debit_tot * (t_local - t_debut))

            # acceleration due a la gravite
            a_grav = -(GxM / (r ** 3)) * pos

            # acceleration due aux frottements de l'air
            v_air = np.cross(OMEGA_VEC, pos)
            v_rel = vel - v_air
            v_rel_norm = np.linalg.norm(v_rel)
            rho = atm.density(h)
            if rho > 0.0 and v_rel_norm > 0.0:
                a_aero = -0.5 * rho * ca_tot * v_rel_norm * v_rel / m_t
            else:
                a_aero = np.zeros(3)

            # acceleration due a la poussee (radiale)
            a_poussee = (poussee_tot / m_t) * e_r

            return np.concatenate([vel, a_grav + a_aero + a_poussee])

        X_seg, Y_seg = rk_4(derivatives, t_debut, y_actuel, t_fin, dt) # ici, X = temps, Y = vecteur etat

        if len(liste_t) > 0:
            X_seg = X_seg[1:]
            Y_seg = Y_seg[1:]

        liste_t.extend(X_seg)
        liste_y.extend(Y_seg)
        y_actuel = Y_seg[-1]

        if t_fin > 5.0 and (np.linalg.norm(y_actuel[:3]) - R_0) < 0.0:
            break

    # met sous forme array les listes liste_t, liste_y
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

    idx_apo = int(np.argmax(h_arr)) # index de l'altitude a l'apogee
    return {"t": t_arr,"y": y_arr,"h": h_arr, "v_rad": v_rad_arr, "v_tang": v_tang_arr, "h_apogee": h_arr[idx_apo], "t_apogee": t_arr[idx_apo], "vr_apogee": v_rad_arr[idx_apo], "vt_apogee": v_tang_arr[idx_apo]}


def trouver_duree_poussee_radiale(t_min=0.0, t_max=300.0, n_iter=25, dt=0.5):
    """
    Recherche la duree de poussee radiale donnant h_apogee = 400 km.
    """
    for _ in range(n_iter):
        t_milieu = 0.5 * (t_min + t_max)
        res = simuler_phase1(duree_poussee=t_milieu, dt=dt)
        if res["h_apogee"] < ALTITUDE_CIBLE:
            t_min = t_milieu
        else:
            t_max = t_milieu
    return 0.5 * (t_min + t_max)


if __name__ == "__main__":
    duree_opt = trouver_duree_poussee_radiale()
    res = simuler_phase1(duree_poussee=duree_opt, dt=0.5)
    print(f"[Phase 1] Duree de poussee radiale : {duree_opt:.2f} s")
    print(f"[Phase 1] Apogee : {res['h_apogee']/1000:.2f} km a t = {res['t_apogee']:.1f} s")
    print(f"[Phase 1] v_rad = {res['vr_apogee']:.2f} m/s | v_tang = {res['vt_apogee']:.2f} m/s")
