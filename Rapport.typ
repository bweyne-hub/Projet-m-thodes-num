#set page(paper: "a4", margin: (x: 1.8cm, y: 1.8cm))
#set par(justify: true, leading: 0.65em)
#set heading(numbering: none)

#show heading.where(level: 1): it => [
  #set text(size: 16pt, weight: "bold")
  #block(below: 0.8em)[#it.body]
]

#show heading.where(level: 2): it => [
  #set text(size: 12.5pt, weight: "bold")
  #block(above: 1em, below: 0.5em)[#it.body]
]

#show heading.where(level: 3): it => [
  #set text(size: 11pt, weight: "bold")
  #block(above: 0.8em, below: 0.4em)[#it.body]
]

= LPHYS1201 - Rapport projet lancement de fusée - Groupe B

== 1. Introduction de la problématique

Le but de ce projet est de simuler la mise en orbite à une altitude $h_"cible" = 400 " [km]"$ d'une fusée composée de trois étages (basée sur la structure d'une fusée Soyouz).
Pour ce faire, nous devrons implémenter un modèle physique prenant en compte les forces de gravité, de frottements de l'air, de poussée des moteurs, la rotation de la Terre et la masse variable de la fusée.

== 2. Modèles utilisés

Nous nous placerons, pour l'ensemble de la résolution du système, dans un référentiel inertiel géocentrique $(O, arrow(e)_x, arrow(e)_y, arrow(e)_z)$. Le mouvement de la fusée dans ce référentiel est donné par
$ m(t) (d^2 arrow(r)) / (d t^2) = arrow(F)_"grav" (arrow(r)) + arrow(F)_"frot" (arrow(r), arrow(v)) + arrow(F)_"poussée" (t), $
où

- $arrow(r)$ et $arrow(v)$ sont respectivement les vecteurs position et vitesse de la fusée.

- $arrow(F)_"poussée" (t) = P_"tot" (t) arrow(u)_"poussée" (t)$ est la poussée de la fusée au temps $t$, avec $P_"tot" (t)$ la somme des poussées des moteurs restant et $arrow(u)_"poussée" (t)$ un vecteur unitaire indicant l'orientation de cette force.

- $arrow(F)_"grav" (arrow(r)) = - (G M_"Terre" m(t)) / r^3 arrow(r),$ avec $r = norm(arrow(r)).$ 

- $arrow(F)_"frot" = - (rho C_A norm(arrow(v)_"rel")) / 2 arrow(v)_"rel"$ donne les forces de frottement de l'air pour un étage, où

  - $arrow(v)_"rel" = arrow(v) - arrow(omega) times arrow(r)$ est la vitesse de l'étage relative à l'air,

  - $rho(h) = rho(h_0) (T_0 / (T_0 - L_B (h - h_0)))^(1 - (g kappa) / L_B)$ est le modèle simpifié de l'atmosphère,

  - La rotation de la Terre est donnée par sa vitesse angulaire : $omega = (2 pi) / T_"rotation" = 7,292115 dot 10^(-5) " [rad/s],"$ donc $arrow(omega) = (0, 0, omega).$

== 3. Structure du code et résolution numérique

Pour résoudre le problème, nous utiliserons l'algorithme Runge-Kutta d'ordre 4 pour les équations différentielles (RK4).

Le code sera découpé en cinq parties prenant la structure suivante :

+ *initiation.py*

  Ce fichier fixera toutes les constantes physiques, les coordonnées de lancement de la fusée (Kourou) et les classes essentielles pour le modèle. Nous implémenterons aussi dans cette partie les fonctions utiles pour RK4 (tirées du cours sur les méthodes numériques) et une fonction de configuration de la fusée permettant de choisir les paramètres en prenant ceux de la feuille de consignes ou des paramètres ajustés afin de réussir la mise en orbite.

+ *phase1.py*

  Nous simulerons dans un premier temps un tir purement radial de la fusée et calculerons par dichotomie la durée d'accélération nécéssaire afin que l'on obtienne une vitesse radiale nulle à 400 km d'altitude.

+ *phase2.py*

  Nous intégrerons à la fonction de simulation le "gravity turn" en faisant pencher progressivement la fusée par rapport à la composante radiale de son vecteur position jusqu'à ce que sa poussée soit purement tangentielle. Nous choisirons une loi d'inclinaison linéaire :

  $ alpha(t) = pi / 2 (t - t_"turn") / (t_"horiz" - t_"turn") " [rad]" $

  Avec $t_"turn" = 6.0612 " [s]"$ et $t_"horiz" = 268.6818 " [s]"$ les instants où la fusée commence l'inclinaison et où son orientation est purement tangentielle.

+ *mission_complete.py*

  Dans ce code, nous reprendrons la phase 2 en ajoutant le calcul de la trajectoire de retombée des etages detachés. De plus, nous implémenterons un ordinateur de bord pour stabiliser l'orbite circulaire autour de $400 " [km]"$ et nous calculerons l'acceleration subie par les cosmonautes $[g]$.

  Pour l'ordinateur de bord, nous utiliserons un système de régulateur PID (Proportionnel, Intégral, Dérivé) qui se traduira dans notre cas par les équations :

  $ arrow(a)_("corr, radiale") = -K_p arrow(epsilon)_(arrow(r)) (t) - K_d d / (d t) arrow(epsilon)_(arrow(r)) (t), quad arrow(a)_("corr, tangentielle") = -K_v arrow(epsilon)_(arrow(v)_t) (t) $

  où
  - $arrow(epsilon)_(arrow(r)) (t) = arrow(r) - arrow(r)_"cible"$ est l'erreur sur le rayon ;

  - $d / (d t) arrow(epsilon)_(arrow(r)) (t) = arrow(v)_r$ est la vitesse radiale ;

  - $arrow(epsilon)_(arrow(v)_t) (t) = arrow(v) - arrow(v)_"orb cible"$ est l'erreur sur la vitesse tangentielle ;

  - $K_p$, $K_d$ sont respectivement le gain proportionnel et le gain dérivé pour $epsilon_r$ ;

  - $K_v$ est le gain proportionnel pour $epsilon_(v_t).$

  Les signes $(-)$ viennent du fait que les corrections vont à l'encontre des fonctions d'erreurs.

  La fonction de correction finale est la poussée $arrow(F)_"corr"$ donnée par $arrow(F)_"corr" = m_"tot" (arrow(a)_("corr, radiale") + arrow(a)_("corr, tangentielle")).$
  Pour plus de réalisme, nous poserons une limite à la norme de $arrow(F)_"corr"$ à $20 000 " [N]."$

+ *main.py*

  Ce code comporte 4 fonctions affichant respectivement :
  - Les graphiques de la phase 1 : altitude et vitesse de la fusée en fonction du temps
  - Les graphiques de la mission complète : altitude, vitesse de la fusée et accélération ressentie par les cosmonautes en fonction du temps.
  - Une première animation fixe par rapport à la Terre dans le plan altitude / distance vers l'Est par rapport à Kourou.
  - Une deuxième animation de la trajectoire de la fusée autour de la Terre

  De plus, dans le terminal, ce code affichera les valeurs numériques pour la phase 1, la mission complète sans paramètres ajustés et la mission complète avec ou sans ordinateur de bord.

== 4. Discussion des résultats

=== 4.1. Phase 1

Lorsqu'on simule la phase 1 (dont le but était de trouver la durée d'accélération nécéssaire pour atteindre l'altitude $h_"cible" = 400 " [km]"$) on obtient, pour les paramètres initiaux de la fusée, des résultats vraissemblables, aussi bien graphiquement que numériquement. La vitesse radiale de la fusée s'annulle bien à $h_"cible"$, puis la fusée retombe car sa vitesse tangentielle est largement insuffisante pour maintenir l'orbite. (résultats donnés par "etape 1 : phase 1" dans le code main.py)

#align(center)[
  #image("Figure_1.png", width: 10cm)
]

=== 4.2. Phase 2 (et mission complète) avec les paramètres initiaux

Comme on pouvait s'y attendre, la fusée retombe car les paramètres proposés dans les consignes ne lui permettent pas d'atteindre la vitesse et l'altitude suffisantes. (c'est le résultat de "etape 2" dans le code main.py)

=== 4.3. Mission complète avec les paramètres ajustés et avec/sans ordinateur de bord

Dans le code des main.py, le résultat de "etape 3" nous donne :
- Sans ordinateur de bord $->$ alt min : 181.6 km | alt max : 810.3 km ;
- Avec ordinateur de bord $->$ alt min : 399.9 km | alt max : 479.0 km ;

pour les altitudes après la première fois que la fusée ait atteint $h_"cible".$

On observe bien sur le graphique montrant l'altitude en fonction du temps sans ordinateur de bord que la fusée oscille avec une grande amplitude autour de $h_"cible".$ L'ordinateur de bord joue donc un rôle décisif pour ramener la fusée sur un orbite stable. Les résultats sont vraissemblables. On remarque de plus que le modèle d'ordinateur de bord choisi corrige assez rapidement la trajectoire de la fusée.

#align(center)[
  #image("Figure_2.png", width: 10cm)
]

=== 4.4. Animations

Concernant les animations, nous avons quelques remarques à faire :
On remarque que dans les deux animations, la fusée semble démarrer avec une vitesse tangentielle initiale non-nulle. En relisant nos codes, nous ne comprenons pas d'où vient ce problème. Nous pouvons cependant émettre l'une ou l'autre hypothèse : cela pourrait venir d'un changement de référentiel incomplet entre l'inertiel et le fixe par rapport à Kourou, ou simplement d'une imperfection dans le marquage des points lors de l'animation.

#align(center)[
  #grid(
    columns: 2,
    gutter: 1em,
    image("Figure_3.png", width: 8cm),
    image("Figure_4.png", width: 7cm),
  )
]

== 5. Contribution individuelle des membres du groupe

- Baptiste Weynants : Structure principale du code et écriture du rapport.
- Ionel Devaux : Indisposé à travailler pendant une partie de la période consacrée au projet (maladie). Correction de la documentation du code et écriture du rapport.

== 6. Descritption de l'utilisation des outils d'IA

Lors de la réalisation de ce projet, nous avons été assisté par l'IA Gemini dans les points suivants :
- Nous lui avons posé plusieurs questions pour mieux comprendre le fonctionnement de la bibliothèque python "numpy" (ex : structure des "array", "zeros", etc).
- Lorsque nous nous perdions à force d'ajouter et de parcourir de plus en plus de lignes de codes, nous obtenions des erreurs sans les comprendres. L'IA nous a permis de réorganiser et clarifier nos idées pour mieux les implémenter.
- Pour le code "mission_complete" : L'IA a permis de rassembler les idées de chacunes des fonctions que nous arrivions à concevoir indépendamment les unes des autres mais pas en un seul code.
- Pour le code main.py : Nous avons beaucoup de mal à utiliser "matplotlib". L'IA nous a donc fourni le code complet pour cette partie du projet. Nous avons ensuite relu, compris et documenté ce code.
- Pour certaines valeurs numériques (notamment dans les paramètres ajustés de la fusée), nous avons demandé à l'IA de trouver des valeurs optimisées. Nous avions aussi pensé à écrire un code pour les optimisations, mais par manque de temps nous nous sommes concentrés sur le sujet principal et avons laissé cette tâche à l'IA.

== 7. Références

Voici une liste des sources utilisées dans le cadre de ce projet :

- Hay, A. (2022). The Tsiolkovsky Rocket Equation A parallel derivation. Addendum To PRINCIPIUM, 4. #link("https://i4is.org/wp-content/uploads/2022/04/The-Rocket-Equation-Principium_Addendum_7-converted.pdf")
- (2026, 15 novembre). Équation de Tsiolkovski. #link("https://fr.wikipedia.org/wiki/%C3%89quation_de_Tsiolkovski")
- Régulateur PID — Wikipédia. (2026, 3 février). #link("https://fr.wikipedia.org/wiki/R%C3%A9gulateur_PID#Liens_externes")
- de Favereau de Jeneret, J. Moodle. LPHYS1201 - Informatique et méthodes numériques. Méthodes numériques 1: équations différentielles.