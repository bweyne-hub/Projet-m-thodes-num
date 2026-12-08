"""
graphes_et_animations.py
------------------------
Fichier principal tres simple pour lancer les simulations et afficher :
1. Les graphiques de la Phase 1 (tir radial)
2. Les graphiques de la mission complete (altitude, vitesse, acceleration en g)
3. L'animation 1 : le decollage et la chute des etages depuis Kourou
4. L'animation 2 : la trajectoire de la fusee autour de la Terre

Comment l'utiliser ?
Il suffit d'executer ce fichier (bouton Run dans VS Code / Spyder ou `python graphes_et_animations.py`).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# On importe les constantes et les fonctions depuis nos autres fichiers
from initiation import R_0, R_TARGET, V_ORB_TARGET, OMEGA_VEC
from phase1 import simuler_phase1, trouver_duree_poussee_radiale
from mission_complete import simuler_mission_complete


# ==============================================================================
# PARTIE 1 : AFFICHER LES GRAPHIQUES DE LA PHASE 1 (TIR RADIAL)
# ==============================================================================
def afficher_graphiques_phase1(resultat_phase1, duree_poussee):
    # On recupere les listes de donnees depuis le dictionnaire
    temps = resultat_phase1["t"]
    altitude_km = resultat_phase1["h"] / 1000.0
    vitesse_radiale = resultat_phase1["v_rad"]
    vitesse_tangentielle = resultat_phase1["v_tang"]

    # On cree une fenetre avec 2 graphiques l'un au-dessus de l'autre
    plt.figure(figsize=(8, 6))

    # --- Graphique du haut : Altitude ---
    plt.subplot(2, 1, 1)
    plt.plot(temps, altitude_km, color="blue", label="Altitude de la fusee")
    plt.axhline(400.0, color="red", linestyle="--", label="Altitude cible (400 km)")
    plt.ylabel("Altitude [km]")
    plt.title("Phase 1 : Tir purement radial (coupure a " + str(round(duree_poussee, 1)) + " s)")
    plt.legend()
    plt.grid(True)

    # --- Graphique du bas : Vitesses ---
    plt.subplot(2, 1, 2)
    plt.plot(temps, vitesse_radiale, color="green", label="Vitesse radiale (dr/dt)")
    plt.plot(temps, vitesse_tangentielle, color="purple", label="Vitesse tangentielle")
    plt.xlabel("Temps [s]")
    plt.ylabel("Vitesse [m/s]")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# PARTIE 2 : AFFICHER LES GRAPHIQUES DE LA MISSION COMPLETE
# ==============================================================================
def afficher_graphiques_mission(res_sans_obc, res_avec_obc):
    # Conversion du temps en minutes et de l'altitude en kilometres
    temps_sans = res_sans_obc["t"] / 60.0
    alt_sans_km = res_sans_obc["h"] / 1000.0

    temps_avec = res_avec_obc["t"] / 60.0
    alt_avec_km = res_avec_obc["h"] / 1000.0
    v_tang = res_avec_obc["v_tang"]
    v_rad = res_avec_obc["v_rad"]
    acc_g = res_avec_obc["acc_g"]

    plt.figure(figsize=(9, 9))

    # --- Graphique 1 : Comparaison de l'altitude avec et sans ordinateur de bord ---
    plt.subplot(3, 1, 1)
    plt.plot(temps_sans, alt_sans_km, "--", color="gray", label="Sans ordinateur de bord")
    plt.plot(temps_avec, alt_avec_km, "-", color="blue", label="Avec ordinateur de bord (OBC)")
    plt.axhline(400.0, color="red", linestyle=":", label="Orbite cible (400 km)")
    plt.ylabel("Altitude [km]")
    plt.title("Stabilite de l'orbite et acceleration subie par les cosmonautes")
    plt.legend()
    plt.grid(True)

    # --- Graphique 2 : Vitesse tangentielle et vitesse radiale ---
    plt.subplot(3, 1, 2)
    plt.plot(temps_avec, v_tang, color="green", label="Vitesse tangentielle")
    plt.plot(temps_avec, v_rad, color="purple", label="Vitesse radiale")
    plt.axhline(V_ORB_TARGET, color="black", linestyle=":", label="Vitesse orbitale cible")
    plt.ylabel("Vitesse [m/s]")
    plt.legend()
    plt.grid(True)

    # --- Graphique 3 : Acceleration ressentie par les cosmonautes (en g) ---
    plt.subplot(3, 1, 3)
    plt.plot(temps_avec, acc_g, color="orange", label="Acceleration ressentie [g]")
    plt.xlabel("Temps de vol [minutes]")
    plt.ylabel("Acceleration [g]")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# PARTIE 3 : ANIMATION 1 (DECOLLAGE ET CHUTE DES ETAGES)
# ==============================================================================
def lancer_animation_decollage(resultat):
    temps = resultat["t"]
    positions = resultat["y"][:, :3]  # Colonnes x, y, z de la fusee
    altitudes = resultat["h"]

    # Point de depart (Kourou a t = 0) et direction horizontale vers l'Est
    depart = positions[0]
    direction_est = np.cross(OMEGA_VEC, depart)
    direction_est = direction_est / np.linalg.norm(direction_est)

    # On calcule la distance horizontale (km) et l'altitude (km) de la fusee
    nombre_points = len(temps)
    x_fusee = np.zeros(nombre_points)
    y_fusee = np.zeros(nombre_points)

    for i in range(nombre_points):
        deplacement = positions[i] - depart
        x_fusee[i] = np.dot(deplacement, direction_est) / 1000.0
        y_fusee[i] = altitudes[i] / 1000.0

    # On fait la meme chose pour les boosters largues
    temps_boosters, etat_boosters = resultat["chute_boosters"]
    pos_boosters = etat_boosters[:, :3]
    x_boosters = np.zeros(len(temps_boosters))
    y_boosters = np.zeros(len(temps_boosters))

    for i in range(len(temps_boosters)):
        deplacement = pos_boosters[i] - depart
        x_boosters[i] = np.dot(deplacement, direction_est) / 1000.0
        y_boosters[i] = (np.linalg.norm(pos_boosters[i]) - R_0) / 1000.0

    # Et la meme chose pour le 2e etage largue
    temps_etage2, etat_etage2 = resultat["chute_etage2"]
    pos_etage2 = etat_etage2[:, :3]
    x_etage2 = np.zeros(len(temps_etage2))
    y_etage2 = np.zeros(len(temps_etage2))

    for i in range(len(temps_etage2)):
        deplacement = pos_etage2[i] - depart
        x_etage2[i] = np.dot(deplacement, direction_est) / 1000.0
        y_etage2[i] = (np.linalg.norm(pos_etage2[i]) - R_0) / 1000.0

    # On anime uniquement les 700 premieres secondes (decollage + retombee des etages)
    limite_indices = 0
    for i in range(nombre_points):
        if temps[i] <= 700.0:
            limite_indices = i

    # Creation de la figure
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color="green", linewidth=2, label="Sol (Kourou)")
    ax.set_xlim(-50, 1200)
    ax.set_ylim(-10, 450)
    ax.set_xlabel("Distance horizontale vers l'Est [km]")
    ax.set_ylabel("Altitude [km]")
    ax.set_title("Animation 1 : Decollage et chute des etages")
    ax.grid(True)

    # Courbes vides qui seront remplies image par image
    courbe_fusee, = ax.plot([], [], "b-", linewidth=2, label="Fusee Soyouz")
    point_fusee, = ax.plot([], [], "bo", markersize=6)

    courbe_boosters, = ax.plot([], [], "r--", label="Boosters largues")
    point_boosters, = ax.plot([], [], "rx", markersize=6)

    courbe_etage2, = ax.plot([], [], "m--", label="2e etage largue")
    point_etage2, = ax.plot([], [], "m^", markersize=6)

    texte_info = ax.text(0.03, 0.92, "", transform=ax.transAxes)
    ax.legend(loc="upper right")

    # Fonction appelee a chaque image de l'animation
    def image_suivante(numero_image):
        t_maintenant = temps[numero_image]

        # Mise a jour de la fusee
        courbe_fusee.set_data(x_fusee[:numero_image + 1], y_fusee[:numero_image + 1])
        point_fusee.set_data([x_fusee[numero_image]], [y_fusee[numero_image]])

        # Mise a jour des boosters s'ils sont deja detaches
        if t_maintenant >= resultat["t_sep_b"]:
            index_b = 0
            for k in range(len(temps_boosters)):
                if temps_boosters[k] <= t_maintenant:
                    index_b = k
            courbe_boosters.set_data(x_boosters[:index_b + 1], y_boosters[:index_b + 1])
            point_boosters.set_data([x_boosters[index_b]], [y_boosters[index_b]])

        # Mise a jour du 2e etage s'il est deja detache
        if t_maintenant >= resultat["t_sep_2"]:
            index_2 = 0
            for k in range(len(temps_etage2)):
                if temps_etage2[k] <= t_maintenant:
                    index_2 = k
            courbe_etage2.set_data(x_etage2[:index_2 + 1], y_etage2[:index_2 + 1])
            point_etage2.set_data([x_etage2[index_2]], [y_etage2[index_2]])

        texte_info.set_text("Temps : " + str(int(t_maintenant)) + " s | Altitude : " + str(round(y_fusee[numero_image], 1)) + " km")
        return courbe_fusee, point_fusee, courbe_boosters, point_boosters, courbe_etage2, point_etage2, texte_info

    # On avance de 3 pas de temps par image pour que l'animation soit fluide
    liste_images = range(0, limite_indices, 3)
    animation = FuncAnimation(fig, image_suivante, frames=liste_images, interval=30, blit=True)
    plt.tight_layout()
    plt.show()
    return animation


# ==============================================================================
# PARTIE 4 : ANIMATION 2 (TRAJECTOIRE AUTOUR DE LA TERRE)
# ==============================================================================
def lancer_animation_orbite(resultat):
    temps = resultat["t"]
    x_km = resultat["y"][:, 0] / 1000.0
    y_km = resultat["y"][:, 1] / 1000.0
    alt_km = resultat["h"] / 1000.0

    # Dessin du cercle de la Terre et de l'orbite cible a 400 km
    angles = np.linspace(0, 2 * np.pi, 300)
    x_terre = (R_0 / 1000.0) * np.cos(angles)
    y_terre = (R_0 / 1000.0) * np.sin(angles)

    x_cible = (R_TARGET / 1000.0) * np.cos(angles)
    y_cible = (R_TARGET / 1000.0) * np.sin(angles)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.fill(x_terre, y_terre, color="skyblue", alpha=0.6, label="Terre")
    ax.plot(x_terre, y_terre, color="blue")
    ax.plot(x_cible, y_cible, "--", color="red", label="Orbite cible (400 km)")

    courbe_orbite, = ax.plot([], [], "k-", linewidth=1.5, label="Trajectoire Soyouz")
    point_capsule, = ax.plot([], [], "ro", markersize=6, label="Capsule Soyouz")
    texte_info = ax.text(0.03, 0.94, "", transform=ax.transAxes)

    ax.set_aspect("equal")
    ax.set_xlim(-8000, 8000)
    ax.set_ylim(-8000, 8000)
    ax.set_xlabel("X [km]")
    ax.set_ylabel("Y [km]")
    ax.set_title("Animation 2 : Trajectoire autour de la Terre")
    ax.legend(loc="lower right")
    ax.grid(True)

    def image_suivante(numero_image):
        courbe_orbite.set_data(x_km[:numero_image + 1], y_km[:numero_image + 1])
        point_capsule.set_data([x_km[numero_image]], [y_km[numero_image]])
        minutes = round(temps[numero_image] / 60.0, 1)
        altitude = round(alt_km[numero_image], 1)
        texte_info.set_text("Temps : " + str(minutes) + " min | Altitude : " + str(altitude) + " km")
        return courbe_orbite, point_capsule, texte_info

    # On avance de 25 pas de temps par image
    liste_images = range(0, len(temps), 25)
    animation = FuncAnimation(fig, image_suivante, frames=liste_images, interval=30, blit=True)
    plt.tight_layout()
    plt.show()
    return animation


# ==============================================================================
# PARTIE 5 : PROGRAMME PRINCIPAL (LANCEMENT DE TOUT LE PROJET)
# ==============================================================================
if __name__ == "__main__":
    # --- 1. Lancement de la Phase 1 (tir purement radial) ---
    print("--- ETAPE 1 : PHASE 1 (TIR RADIAL) ---")
    duree_optimale = trouver_duree_poussee_radiale()
    resultat_p1 = simuler_phase1(duree_poussee=duree_optimale, dt=0.5)

    print("Duree de poussee trouvee :", round(duree_optimale, 2), "secondes")
    print("Altitude maximale atteinte :", round(resultat_p1["h_apogee"] / 1000.0, 2), "km")
    afficher_graphiques_phase1(resultat_p1, duree_optimale)

    # --- 2. Test avec les parametres initiaux de l'enonce ---
    print("\n--- ETAPE 2 : TEST AVEC LES PARAMETRES INITIAUX ---")
    resultat_initial = simuler_mission_complete(
        utiliser_parametres_ajustes=False,
        activer_ordinateur_bord=False,
        t_max=5600.0
    )
    alt_max_init = np.max(resultat_initial["h"]) / 1000.0
    print("Avec les parametres initiaux, altitude max :", round(alt_max_init, 1), "km (la fusee retombe)")

    # --- 3. Mission complete avec parametres ajustes et ordinateur de bord ---
    print("\n--- ETAPE 3 : MISSION COMPLETE AVEC PARAMETRES AJUSTES ---")
    resultat_sans_obc = simuler_mission_complete(
        utiliser_parametres_ajustes=True,
        activer_ordinateur_bord=False,
        t_max=11500.0
    )
    resultat_avec_obc = simuler_mission_complete(
        utiliser_parametres_ajustes=True,
        activer_ordinateur_bord=True,
        t_max=11500.0
    )

    # On calcule l'altitude minimale et maximale une fois en orbite (apres 600 s)
    # Note : on cree un filtre separe pour chaque simulation car elles n'ont pas forcement la meme duree
    filtre_sans = resultat_sans_obc["t"] > 600.0
    if np.any(filtre_sans):
        altitudes_orbite_sans = resultat_sans_obc["h"][filtre_sans] / 1000.0
        print("Sans ordinateur de bord -> min :", round(np.min(altitudes_orbite_sans), 1), "km | max :", round(np.max(altitudes_orbite_sans), 1), "km")
    else:
        print("Sans ordinateur de bord -> la fusee est retombee avant 600 s")

    filtre_avec = resultat_avec_obc["t"] > 600.0
    if np.any(filtre_avec):
        altitudes_orbite_avec = resultat_avec_obc["h"][filtre_avec] / 1000.0
        print("Avec ordinateur de bord -> min :", round(np.min(altitudes_orbite_avec), 1), "km | max :", round(np.max(altitudes_orbite_avec), 1), "km")

    acc_max = np.max(resultat_avec_obc["acc_g"])
    print("Acceleration maximale ressentie par les cosmonautes :", round(acc_max, 2), "g")

    afficher_graphiques_mission(resultat_sans_obc, resultat_avec_obc)

    # --- 4. Lancement des deux animations ---
    print("\n--- ETAPE 4 : ANIMATIONS ---")
    anim1 = lancer_animation_decollage(resultat_avec_obc)
    anim2 = lancer_animation_orbite(resultat_avec_obc)
