"""
Simulation complete :
1. Ascension avec "gravity turn" et separation des etages
2. Calcul de la trajectoire de retombee des etages detaches
3. Ordinateur de bord pour stabiliser l'orbite circulaire autour de 400 km
4. Calcul de l'acceleration subie par les cosmonautes [g]
"""

import numpy as np
from initiation import R_0, PETIT_G, GM, ALTITUDE_CIBLE, R_CIBLE, V_ORB_CIBLE, OMEGA_VEC, Atmosphere, rk_4, etat_initial_kourou, configurer_fusee


def simuler_chute_etage(t_sep, etat_sep, masse_vide, ca_etage, dt=2.0, t_max=1500.0):
    """
    simulation de la chute d'un etage apres sa separation jusqu'au sol (h = 0).
    """
    atm = Atmosphere()

    def derivatives_debris(t_local, etat):
        pos = etat[:3]
        vel = etat[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        a_grav = -(GM / (r ** 3)) * pos

        v_air = np.cross(OMEGA_VEC, pos)
        v_rel = vel - v_air
        v_rel_norm = np.linalg.norm(v_rel)
        rho = atm.density(h)
        if rho > 0.0 and v_rel_norm > 0.0:
            a_frot = -0.5 * rho * ca_etage * v_rel_norm * v_rel / masse_vide
        else:
            a_frot = np.zeros(3)

        return np.concatenate([vel, a_grav + a_frot])

    t_valeurs = [t_sep]            # liste contenant toutes les valeurs de temps apres la separation
    y_valeurs = [etat_sep.copy()]  # liste contenant tous les vecteurs etat du debris apres la separation
    t_actuel = t_sep
    y_actuel = etat_sep.copy()

    while t_actuel < t_max:
        _, Y_step = rk_4(derivatives_debris, t_actuel, y_actuel, t_actuel + dt, dt)
        y_actuel = Y_step[-1]
        t_actuel += dt
        t_valeurs.append(t_actuel)
        y_valeurs.append(y_actuel)

        if np.linalg.norm(y_actuel[:3]) - R_0 <= 0.0:
            break

    return np.array(t_valeurs), np.array(y_valeurs)


def simuler_mission_complete(utiliser_parametres_ajustes=True, activer_ordinateur_bord=True, t_turn=6.0612, t_horiz=268.6818, dt=0.5, t_max=11500.0):
    """
    Simule la mission complete :
    - Ascension propulsee + separation des etages
    - Mise en orbite et correction par ordinateur de bord
    - Calcul de l'acceleration ressentie par les cosmonautes
    - Simulation de la retombee des boosters et du 2e etage
    """
    atm = Atmosphere()
    booster, etage2, etage3, soyuz = configurer_fusee(utiliser_parametres_ajustes)

    t_fin_b = booster.max_burn_time()
    t_fin_2 = etage2.max_burn_time()
    t_fin_3 = etage3.max_burn_time()

    t_actuel = 0.0
    y_actuel = etat_initial_kourou()

    moteur_principal_coupe = False # on coupera le moteur principal lorqu'on aura atteint ALTITUDE_CIBLE et V_ORB_CIBLE
    etat_sep_boosters = None       # determine si les boosters ont ete largues
    etat_sep_etage2 = None         # determine si l'etage 2 a ete largue

    liste_t = []
    liste_y = []
    liste_h = []
    liste_v_rad = []
    liste_v_tang = []
    liste_acc_g = []
    liste_ob_actif = []

    while t_actuel <= t_max:
        pos = y_actuel[:3]
        vel = y_actuel[3:]
        r = np.linalg.norm(pos)
        h = r - R_0

        # Repere local radial / tangentiel
        e_r = pos / r
        v_rad = float(np.dot(vel, e_r))
        v_tang_vec = vel - v_rad * e_r
        v_tang = float(np.linalg.norm(v_tang_vec))
        e_t = v_tang_vec / v_tang if v_tang > 0.0 else np.zeros(3)

        # Sauvegarde de l'etat au moment du largage des etages
        if etat_sep_boosters is None and t_actuel >= t_fin_b:
            etat_sep_boosters = (t_actuel, y_actuel.copy())

        if etat_sep_etage2 is None and t_actuel >= t_fin_2:
            etat_sep_etage2 = (t_actuel, y_actuel.copy())

        # Calcul des masses et C_A des etages encore attaches
        fuel_b = max(0.0, booster.m_fuel - booster.fuel_debit * min(t_actuel, t_fin_b))
        fuel_2 = max(0.0, etage2.m_fuel - etage2.fuel_debit * min(t_actuel, t_fin_2))
        fuel_3 = max(0.0, etage3.m_fuel - etage3.fuel_debit * max(0.0, min(t_actuel - t_fin_2, t_fin_3)))

        masse_tot = soyuz.m_vide
        ca_tot = soyuz.C_a

        if t_actuel < t_fin_b:
            masse_tot += 4 * (booster.m_vide + fuel_b)
            ca_tot += 4 * booster.C_a

        if t_actuel < t_fin_2:
            masse_tot += etage2.m_vide + fuel_2
            ca_tot += etage2.C_a

        if t_actuel < t_fin_2 + t_fin_3:
            masse_tot += etage3.m_vide + fuel_3
            ca_tot += etage3.C_a

        # Coupure de la propulsion principale une fois l'orbite atteinte a V_ORB_CIBLE
        if not moteur_principal_coupe:
            if h >= ALTITUDE_CIBLE - 2000.0 and v_tang >= V_ORB_CIBLE - 15.0:
                moteur_principal_coupe = True

        # Determination de la poussee instantanee
        poussee_vec = np.zeros(3)
        ob_en_marche = 0.0
        if not moteur_principal_coupe:
            # Phase d'assension
            poussee_tot = 0.0
            if t_actuel < t_fin_b:
                poussee_tot += 4 * booster.poussee
            if t_actuel < t_fin_2:
                poussee_tot += etage2.poussee
            if t_fin_2 <= t_actuel < t_fin_2 + t_fin_3:
                poussee_tot += etage3.poussee

            if t_actuel < t_turn:
                alpha = 0.0
            elif t_actuel < t_horiz:
                alpha = (np.pi / 2.0) * (t_actuel - t_turn) / (t_horiz - t_turn)
            else:
                alpha = np.pi / 2.0

            u_poussee = np.cos(alpha) * e_r + np.sin(alpha) * e_t
            poussee_vec = poussee_tot * u_poussee

        elif activer_ordinateur_bord and h > 300000.0:
            # Ordinateur de bord en orbite, on utilise le systeme de regulateur P(I)D (trouve sur internet)
            erreur_r = r - R_CIBLE
            erreur_vt = v_tang - V_ORB_CIBLE

            if abs(erreur_r) > 75.0 or abs(v_rad) > 0.5 or abs(erreur_vt) > 1.5:
                Kp = 1.2e-4         # ponderation de la correction liee a erreur_r (on cherche a atteinde r ~ R_CIBLE)
                Kd = 2.5e-2         # ponderation de la correction liee a v_rad (on cherche a atteindre v_rad ~ 0 a h ~ 400 km)
                Kv = 3.0e-2         # ponderation de la correction liee a erreur_vt (on cherche a atteindre v_tang ~ V_ORB_CIBLE)

                a_corr_r = -Kp * erreur_r - Kd * v_rad  # acceleration radiale de correction proposee par l'ob
                a_corr_t = -Kv * erreur_vt              # acceleration tangentielle proposee par l'ob

                f_corr = masse_tot * (a_corr_r * e_r + a_corr_t * e_t) # poussee de correction proposee par l'ob
                norme_f = np.linalg.norm(f_corr)
                if norme_f > 20000.0:                       # on limite (pour plus de realisme) la poussee de correction maximale a 20000 [N]
                    f_corr = f_corr * (20000.0 / norme_f)   # renormalisation a 20000 N
                poussee_vec = f_corr
                ob_en_marche = 1.0

        # Acceleration ressentie par les cosmonautes [g]
        v_air = np.cross(OMEGA_VEC, pos)
        v_rel = vel - v_air
        rho = atm.density(h)
        f_frot = -0.5 * rho * ca_tot * np.linalg.norm(v_rel) * v_rel
        a_ressentie = np.linalg.norm(poussee_vec + f_frot) / (masse_tot * PETIT_G)

        # Sauvegarde
        liste_t.append(t_actuel)
        liste_y.append(y_actuel.copy())
        liste_h.append(h)
        liste_v_rad.append(v_rad)
        liste_v_tang.append(v_tang)
        liste_acc_g.append(a_ressentie)
        liste_ob_actif.append(ob_en_marche)

        if t_actuel > 10.0 and h < 0.0:
            break

        def derivatives_pas(t_local, etat_local):
            p = etat_local[:3]
            v = etat_local[3:]
            r_loc = np.linalg.norm(p)
            h_loc = r_loc - R_0

            a_g = -(GM / (r_loc ** 3)) * p

            v_r_air = v - np.cross(OMEGA_VEC, p)
            v_r_norm = np.linalg.norm(v_r_air)
            rho_loc = atm.density(h_loc)
            if rho_loc > 0.0 and v_r_norm > 0.0:
                a_a = -0.5 * rho_loc * ca_tot * v_r_norm * v_r_air / masse_tot
            else:
                a_a = np.zeros(3)

            a_p = poussee_vec / masse_tot
            return np.concatenate([v, a_g + a_a + a_p])

        _, Y_step = rk_4(derivatives_pas, t_actuel, y_actuel, t_actuel + dt, dt) # qu'est ce que c'est que "_" ?
        y_actuel = Y_step[-1]
        t_actuel += dt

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

    return {"t": np.array(liste_t), "y": np.array(liste_y), "h": np.array(liste_h), "v_rad": np.array(liste_v_rad), "v_tang": np.array(liste_v_tang), "acc_g": np.array(liste_acc_g), "ob_actif": np.array(liste_ob_actif), "t_sep_b": t_fin_b, "t_sep_2": t_fin_2, "chute_boosters": chute_boosters, "chute_etage2": chute_etage2}


if __name__ == "__main__":
    """ 
    Affiche l'altitude minimum / l'altitude maximum en orbite et l'acceleration ressentie [g] par les cosmonautes
    """
    res = simuler_mission_complete(utiliser_parametres_ajustes=True, activer_ordinateur_bord=True)
    masque_orb = res["t"] > 600.0
    print(f"Altitudes min / max en orbite : {np.min(res["h"][masque_orb])/1000:.1f} [km] / {np.max(res["h"][masque_orb])/1000:.1f} [km]")
    print(f"Acceleration max cosmonautes : {np.max(res["acc_g"]):.2f} [g]")