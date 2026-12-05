"""
graphes_et_animations.py
------------------------
Script principal de visualisation et d'execution :
- Execute et affiche les resultats de la Phase 1 (tir radial)
- Execute et affiche les resultats de la Phase 2 (gravity turn)
- Compare les parametres initiaux et ajustes
- Affiche la stabilite orbitale (avec/sans ordinateur de bord) et l'acceleration en g
- Lance les deux animations demandees :
  1. Decollage et separation/chute des etages dans un plan fixe lie a Kourou
  2. Trajectoire de la fusee autour de la Terre au cours du temps
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from initiation import R_0, R_TARGET, V_ORB_TARGET, OMEGA_VEC
from phase1 import simuler_phase1, trouver_duree_poussee_radiale
from mission_complete import simuler_mission_complete


# ==============================================================================
# 1. GRAPHIQUES DE LA PHASE 1 (TIR RADIAL)
# ==============================================================================
def tracer_phase1(res_p1, duree_opt):
    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    axs[0].plot(res_p1["t"], res_p1["h"] / 1000.0, label="Altitude")
    axs[0].axhline(400.0, color="r", linestyle="--", label="Cible 400 km")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title(f"Phase 1 : Tir radial (coupure a t = {duree_opt:.1f} s)")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(res_p1["t"], res_p1["v_rad"], label="Vitesse radiale (dr/dt)")
    axs[1].plot(res_p1["t"], res_p1["v_tang"], label="Vitesse tangentielle")
    axs[1].set_ylabel("Vitesse [m/s]")
    axs[1].set_xlabel("Temps [s]")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# 2. GRAPHIQUES DE STABILITE ORBITALE ET FACTEUR DE CHARGE (MISSION COMPLETE)
# ==============================================================================
def tracer_mission_complete(res_sans_obc, res_avec_obc):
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


# ==============================================================================
# 3. ANIMATION 1 : DECOLLAGE ET CHUTE DES ETAGES DANS LE PLAN LOCAL
# ==============================================================================
def animer_decollage_et_separation(res):
    t = res["t"]
    pos = res["y"][:, :3]
    h = res["h"]

    # Plan fixe lie a Kourou a t = 0
    pos_0 = pos[0]
    e_est = np.cross(OMEGA_VEC, pos_0)
    e_est = e_est / np.linalg.norm(e_est)

    def projeter_plan_local(positions):
        dist_est = np.dot(positions - pos_0, e_est) / 1000.0
        alt_km = (np.linalg.norm(positions, axis=1) - R_0) / 1000.0
        return dist_est, alt_km

    x_fusee, y_fusee = projeter_plan_local(pos)

    t_b, y_b = res["chute_boosters"]
    xb, yb = projeter_plan_local(y_b[:, :3])

    t_2, y_2 = res["chute_etage2"]
    x2, y2 = projeter_plan_local(y_2[:, :3])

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

        if t_actuel >= res["t_sep_b"]:
            ib = min(np.searchsorted(t_b, t_actuel), len(t_b) - 1)
            ligne_boosters.set_data(xb[:ib + 1], yb[:ib + 1])
            point_boosters.set_data([xb[ib]], [yb[ib]])

        if t_actuel >= res["t_sep_2"]:
            i2 = min(np.searchsorted(t_2, t_actuel), len(t_2) - 1)
            ligne_etage2.set_data(x2[:i2 + 1], y2[:i2 + 1])
            point_etage2.set_data([x2[i2]], [y2[i2]])

        texte_temps.set_text(f"t = {t_actuel:.0f} s | h = {h[frame]/1000:.1f} km")
        return ligne_fusee, point_fusee, ligne_boosters, point_boosters, ligne_etage2, point_etage2, texte_temps

    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
    plt.tight_layout()
    plt.show()
    return anim


# ==============================================================================
# 4. ANIMATION 2 : TRAJECTOIRE AUTOUR DE LA TERRE
# ==============================================================================
def animer_orbite_terre(res):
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
# 5. EXECUTION PRINCIPALE
# ==============================================================================
if __name__ == "__main__":
    # --- Etape 1 : Phase 1 (tir radial) ---
    print("=== PHASE 1 : TIR RADIAL ===")
    duree_opt = trouver_duree_poussee_radiale()
    res_p1 = simuler_phase1(duree_poussee=duree_opt, dt=0.5)
    print(f"Duree optimale : {duree_opt:.2f} s | Apogee : {res_p1['h_apogee']/1000:.2f} km")
    tracer_phase1(res_p1, duree_opt)

    # --- Etape 2 : Comparaison parametres initiaux vs ajustes ---
    print("
=== COMPARAISON PARAMETRES INITIAUX VS AJUSTES ===")
    res_init = simuler_mission_complete(utiliser_parametres_ajustes=False, activer_ordinateur_bord=False, t_max=5600.0)
    print(f"Parametres initiaux -> Altitude max : {np.max(res_init['h'])/1000:.1f} km (retombe sur Terre)")

    # --- Etape 3 : Mission complete avec/sans ordinateur de bord ---
    print("
=== MISSION COMPLETE & ORDINATEUR DE BORD ===")
    res_sans_obc = simuler_mission_complete(utiliser_parametres_ajustes=True, activer_ordinateur_bord=False, t_max=11500.0)
    res_avec_obc = simuler_mission_complete(utiliser_parametres_ajustes=True, activer_ordinateur_bord=True, t_max=11500.0)

    masque_orb = res_avec_obc["t"] > 600.0
    print(f"Sans OBC -> Altitude min/max : {np.min(res_sans_obc['h'][masque_orb])/1000:.1f} / {np.max(res_sans_obc['h'][masque_orb])/1000:.1f} km")
    print(f"Avec OBC -> Altitude min/max : {np.min(res_avec_obc['h'][masque_orb])/1000:.1f} / {np.max(res_avec_obc['h'][masque_orb])/1000:.1f} km")
    print(f"Acceleration max cosmonautes : {np.max(res_avec_obc['acc_g']):.2f} g")

    tracer_mission_complete(res_sans_obc, res_avec_obc)

    # --- Etape 4 : Animations ---
    anim1 = animer_decollage_et_separation(res_avec_obc)
    anim2 = animer_orbite_terre(res_avec_obc)
