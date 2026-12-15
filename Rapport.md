# LPHYS1201 - Rapport projet lancement de fusée - Groupe B 

## 1. Introduction de la problématique

Le but de ce projet est de simuler la mise en orbite à une altitude $h_{cible} = 400 [km]$ d'une fusée composée de trois étages (basée sur la structure d'une fusée Soyouz).

Pour ce faire, nous devrons implémenter un modèle physique prenant en compte les forces de gravité, de frottements de l'air, de poussée des moteurs, la rotation de la Terre et la masse variable de la fusée.

## 2. Modèles utilisés

Nous nous placerons, pour l'ensemble de la résolution du système, dans un référentiel inertiel géocentrique $ (O, \vec{e}_x, \vec{e}_y, \vec{e}_z) $. Le mouvement de la fusée dans ce référentiel est donné par la seconde loi de Newton :

$$ m(t)\frac{d^2\vec{r}}{dt^2} = \vec{F}_{grav}(\vec{r}) + \vec{F}_{frot}(\vec{r}, \vec{v}) + \vec{F}_{poussée}(t) $$

(où $\vec{r}$ et $\vec{v}$ sont respectivement les vecteurs position et vitesse de la fusée).

- La poussée de chaque moteur sera considérée comme constante, mais la poussée totale varie en fonction du temps. On écrira donc : 
$$ \vec{F}_{poussée}(t) = P_{tot}(t)\,\vec{u}_{poussée}(t) $$
où $ \vec{u}_{poussée}(t) $ est un vecteur unitaire indicant l'orientation de la poussée des moteurs.

- Nous approximerons la Terre comme une sphère, ainsi : 

$$ \vec{F}_{grav}(\vec{r}) = -\dfrac{GM_{Terre} m(t)}{r^3}\vec{r} $$
(avec $ r = \Vert{}\vec{r}\Vert{} $).

- La rotation de la Terre est donnée par sa vitesse angulaire : $ \omega = \frac{2 \pi}{T_{rotation}} = 7,292115.10^{−5} [rad/s] $
Nous écrirons le vecteur de vitesse angulaire :

$$ \vec{\omega} = (0,0,\omega) $$

- Nous travaillerons avec un modèle atmosphérique simplifié donné par :

$$ \rho(h) = \rho(h_0) (\frac{T_0}{T_0 - L_B(h-h_0)})^{1 -g\kappa/L_B} $$

- Les forces de frottements de l'air pour un étage de la fusée sont données par 

$$ \vec{F}_{frot} = -\frac{\rho C_A \Vert{}\vec{v_{rel}}\Vert{}}{2} \vec{v_{rel}}$$

Comme l'air est entrainé par la rotation de la Terre : 

$$ \vec{v}_{air} = \vec{omega} \times \vec{r} $$

Donc la vitesse de l'étage relative à l'air est $\vec{v_{rel}} = \vec{v} - \vec{v_{air}}$

Ainsi, pour l'ensemble de la fusée, on a 



$$ \vec{F}_{frot, tot} = \Sigma_i \vec{F}_{frot, i} $$

## 3. Résolution numérique

Pour résoudre le problème, nous utiliserons l'algorithme Runge-Kutta d'ordre 4 pour les équations différentielles (RK4).

Le code sera découpé en cinq parties prenant la structure suivante :

A. Initiation 

Ce fichier fixera toutes les constantes physiques, les coordonnées de lancement de la fusée (Kourou) et les classes essentielles pour le modèle. 

Nous implémenterons aussi dans cette partie les fonctions utiles pour RK4 (tirées du cours sur les méthodes numériques) et une fonction de configuration de la fusée permettant de choisir les paramètres en prenant ceux de la feuille de consignes ou des paramètres ajustés afin de réussir la mise en orbite.

B. Phase 1

Nous simulerons dans un premier temps un tir purement radial de la fusée et calculerons par dichotomie la durée d'accélération nécéssaire afin que l'on obtienne une vitesse radiale nulle à 400 km d'altitude.

C. Phase 2

Nous intégrerons à la fonction de simulation le "gravity turn" en faisant pencher progressivement la fusée par rapport à la composante radiale de son vecteur position jusqu'à ce que sa poussée soit purement tangentielle. Nous choisirons une loi d'inclinaison linéaire :

$$ \alpha(t) = \frac{\pi}{2} \frac{t -t_{turn}}{t_{horiz} - t_{turn}} [rad]$$

Avec $ t_{turn} = 6.0612 [s] $ et $ t_{horiz} = 268.6818 [s] $ les instants où la fusée commence l'inclinaison et où son orientation est purement tangentielle.

D. Mission complète

Dans ce code, nous reprendrons la phase 2 en ajoutant le calcul de la trajectoire de retombée des etages detachés.

De plus, nous implémenterons un ordinateur de bord pour stabiliser l'orbite circulaire autour de 400 [km] et nous calculerons l'acceleration subie par les cosmonautes [g].

Pour l'ordinateur de bord, nous utiliserons un système de régulateur PID (Proportionnel, Intégral, Dérivé) qui se traduira dans notre cas par les équations :

$$ \vec{a}_{corr, radiale} = -K_p \vec{\epsilon}_{\vec{r}}(t) - K_d \frac{d}{dt} \vec{\epsilon}_{\vec{r}}(t) $$
$$ \vec{a}_{corr, tangentielle} = -K_v \vec{\epsilon}_{\vec{v}_{t}}(t) $$

où 
- $ \vec{\epsilon}_{\vec{r}}(t) = \vec{r} - \vec{r}_{cible} $ est l'erreur sur le rayon ;

- $ \frac{d}{dt} \vec{\epsilon}_{\vec{r}}(t) = \vec{v}_r $ est la vitesse radiale ;

- $ \vec{\epsilon}_{\vec{v}_{t}}(t) = \vec{v} - \vec{v}_{orb cible} $ est l'erreur sur la vitesse tangentielle ;

- $K_p$, $K_d$ sont respectivement le gain proportionnel et le gain dérivé pour $\epsilon_r$ ;

- $K_v$ est le gain proportionnel pour $\epsilon_{v_t}.$

Les signes (-) viennent du fait que les corrections vont à l'encontre des fonctions d'erreurs.

La fonction de correction finale est la poussée $\vec{F}_{corr}$ donnée par :

$$ \vec{F}_{corr} = m_{tot} (\vec{a}_{corr, radiale} + \vec{a}_{corr, tangentielle}) $$

Pour plus de réalisme, nous poserons une limite à la norme de $\vec{F}_{corr}$ à $20 000 [N].$


E. Graphes et animations 

Ce code comporte 4 fonctions affichant respectivement : 
- Les graphiques de la phase 1 : altitude et vitesse de la fusée en fonction du temps
- Les graphiques de la mission complète : altitude, vitesse de la fusée et accélération ressentie par les cosmonautes en fonction du temps.
- Une première animation fixe par rapport à la Terre dans le plan altitude / distance vers l'Est par rapport à Kourou.
- Une deuxième animation de la trajectoire de la fusée autour de la Terre

## 4. Discussion des résultats

### 4.1. Phase 1

Lorsqu'on simule la phase 1 (dont le but était de trouver la durée d'accélération nécéssaire pour atteindre l'altitude $h_{cible} = 400 [km]$) on obtient, pour les paramètres initiaux de la fusée, des résultats vraissemblables, aussi bien graphiquement que numériquement. La vitesse radiale de la fusée s'annulle bien à $h_{cible}$, puis la fusée retombe car sa vitesse tangentielle est largement insuffisante pour maintenir l'orbite. (résultats donnés par "etape 1 : phase 1" dans le code des graphes et animations)

<img src="Figure_1.png" width ="300">

### 4.2. Phase 2 (et mission complète) avec les paramètres initiaux

Comme on pouvait s'y attendre, la fusée retombe car les paramètres proposés dans les consignes ne lui permettent pas d'atteindre la vitesse et l'altitude suffisantes. (c'est le résultat de "etape 2" dans le code des graphes et animations)

### 4.3. Mission complète avec les paramètres ajustés et avec/sans ordinateur de bord

Dans le code des graphes et animations, le résultat de "etape 3" nous donne :

- Sans ordinateur de bord -> alt min : 181.6 km | alt max : 810.3 km ;

- Avec ordinateur de bord -> alt min : 399.9 km | alt max : 479.0 km ;

pour les altitudes après la première fois que la fusée ait atteint $h_{cible}.$ 

On observe bien sur le graphique montrant l'altitude en fonction du temps sans ordinateur de bord que la fusée oscille avec une grande amplitude autour de $h_{cible}.$ L'ordinateur de bord joue donc un rôle décisif pour ramener la fusée sur un orbite stable. Les résultats sont vraissemblables. On remarque de plus que le modèle d'ordinateur de bord choisi corrige assez rapidement la trajectoire de la fusée. 

<img src="Figure_2.png" width="300">

### 4.4. Animations

Concernant les animations, nous avons quelques remarques à faire : 
On remarque que dans les deux animations, la fusée semble démarrer avec une vitesse tangentielle initiale non-nulle. En relisant nos codes, nous ne comprenons pas d'où vient ce problème. Nous pouvons cependant émettre l'une ou l'autre hypothèse : cela pourrait venir d'un changement de référentiel incomplet entre l'inertiel et le fixe par rapport à Kourou, ou simplement d'une imperfection dans le marquage des points lors de l'animation.

<img src="Figure_3.png" width="200"> <img src="Figure_4.png" width="200">

## 5. Contribution individuelle des membres du groupe

Baptiste Weynants : Structure principale du code et écriture du rapport.

Ionel Devaux : Indisposé à travailler pendant une partie de la période consacrée au projet (maladie). Correction de la documentation du code et écriture du rapport.

## 6. Descritption de l'utilisation des outils d'IA

Lors de la réalisation de ce projet, nous avons été assisté par l'IA Gemini dans les points suivants :
- Nous lui avons posé plusieurs questions pour mieux comprendre le fonctionnement de la bibliothèque python "numpy" (ex : structure des "array", "zeros", etc).
- Lorsque nous nous perdions à force d'ajouter et de parcourir de plus en plus de lignes de codes, nous obtenions des erreurs sans les comprendres. L'IA nous a permis de réorganiser et clarifier nos idées pour mieux les implémenter.
- Pour le code "mission_complete" : L'IA a permis de rassembler les idées de chacunes des fonctions que nous arrivions à concevoir indépendamment les unes des autres mais pas en un seul code.
- Pour le code "graphes_et_animations" : Nous avons beaucoup de mal à utiliser "matplotlib". L'IA nous a donc fourni le code complet pour cette partie du projet. Nous avons ensuite relu, compris et documenté ce code.

## 7. Références

- Hay, A. (2022). The Tsiolkovsky Rocket Equation A parallel derivation. Addendum To PRINCIPIUM, 4. https://i4is.org/wp-content/uploads/2022/04/The-Rocket-Equation-Principium_Addendum_7-converted.pdf
- (2026, 15 novembre). Équation de Tsiolkovski. https://fr.wikipedia.org/wiki/%C3%89quation_de_Tsiolkovski
- Régulateur PID — Wikipédia. (2026, 3 février). https://fr.wikipedia.org/wiki/R%C3%A9gulateur_PID#Liens_externes
- de Favereau de Jeneret, J. Moodle. LPHYS1201 - Informatique et méthodes numériques. Méthodes numériques 1: équations différentielles. 