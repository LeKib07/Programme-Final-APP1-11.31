
#
# Simulation : téléphérique suspendu à un câble entre deux ancrages P1 et P2
#
# Groupe 11.31
#
# Étapes :
#   1. Lieu des positions possibles (ellipse) et position d'équilibre
#   2. Simulation avec force dissipative linéaire en la vitesse tangentielle
#   3. Graphiques avec frottement : trajectoire, positions, vitesses,
#      énergies, rendement
#   4. Largage des cadeaux par la roue à creux :
#      a) conception : position des creux sur le disque
#      b) vérification : simulation du largage avec ce disque
#   5. Diagrammes de phase avec frottement
#   6. Comparaison avec les mesures Tracker
#
# Hypothèses du largage : la roue des cadeaux est située 40 cm plus bas que
# le câble (dh_cadeaux), le cadeau part avec la vitesse du véhicule et la
# résistance de l'air est négligée pendant la chute.
#

import matplotlib.pyplot as plt
import numpy as np

#############################################################
### CONSTANTES ET PARAMÈTRES
#############################################################

g = 9.81          # gravitation [m/s**2]

P1 = (0.0, 5.0)   # ancrage 1 (x, y) [m]
P2 = (15.0, 3.0)  # ancrage 2 (x, y) [m] (H2 = 3 m le jour du concours)

L = 15.5          # longueur du câble [m]
m = 1.0           # masse du prototype avec les cadeaux [kg] (1000 g mesurés, arrondi)
fd = 0.3          # coefficient de frottement visqueux [N*s/m] (à mesurer avec Tracker)
x_butee = 14.0    # butée amortie avant P2 [m] : le véhicule s'y arrête

# Maisons (cibles des cadeaux)
n_maisons = 6
d_poteau = 2.5    # distance poteau - première (ou dernière) maison [m]
d_maisons = 2.0   # distance entre deux maisons [m]
h_maison = 0.0    # hauteur à laquelle le cadeau est réceptionné [m]

# Mécanisme de largage
# La roue roule sur le câble et entraîne (par engrenages) un disque
# percé de creux. Quand un creux passe en bas du disque, un cadeau tombe.
R_roue = 0.0375   # rayon utile des poulies sur le câble [m] (diamètre 7,5 cm) 
R_disque = 0.125  # rayon du disque à creux [m]
rapport = (1/2) * (17/97) * (17/98)   # tours du disque par tour de poulie
                  # courroie 1/2, puis engrenages 17->97 et 17->98 : 289/19012 = 1/65,8
precision = 0.5   # précision de fabrication des creux [degrés]
dh_cadeaux = 0.40 # la roue des cadeaux est plus basse que le câble [m]
                  # (le cadeau part à la hauteur y - dh_cadeaux, pas à y)

# Simulation
step = 0.001      # pas de temps [s]
end = 30.0        # durée de la simulation [s]
x_depart = 0.30   # position horizontale de départ du prototype [m] (0 = à l'aplomb de P1)
du_0 = 0.0        # vitesse initiale [m/s]

# Mesures Tracker
fichier_tracker = "C:/Users/pharm/OneDrive/Pièces jointes/Projet 1/dossier S13/fichier data tracker.py" #chemin d'accès sur mon ordinateur
sens_x = -1       # -1 : dans la vidéo, x diminue quand le véhicule va vers P2


#############################################################
### GÉOMÉTRIE : LE CÂBLE IMPOSE UNE ELLIPSE DE FOYERS P1 ET P2
#############################################################
#Les deux points d'ancrage du câble
x1, y1 = P1
x2, y2 = P2

x0, y0 = (x1 + x2) / 2, (y1 + y2) / 2     # centre de l'ellipse
f = np.hypot(x2 - x1, y2 - y1)            # distance entre les deux foyers
alpha = np.arctan2(y2 - y1, x2 - x1)      # inclinaison de l'ellipse
a = L / 2                                 # demi-grand axe
c = f / 2                                 # distance centre-foyer

if a <= c:
    raise ValueError(f"L doit être supérieur à P1P2 ({f:.3f} m)")

b = np.sqrt(a**2 - c**2)                  # demi-petit axe


def vers_xy(u, v):
    """Passe du repère de l'ellipse (u, v) au repère horizontal/vertical (x, y)."""
    x = x0 + u * np.cos(alpha) - v * np.sin(alpha)
    y = y0 + u * np.sin(alpha) + v * np.cos(alpha)
    return x, y


def v_de_u(u):
    """Branche inférieure de l'ellipse : v en fonction de u."""
    return -b * np.sqrt(1 - u**2 / a**2)


def v1(u):
    """Dérivée première dv/du."""
    return -b**2 * u / (a**2 * v_de_u(u))


def v2(u):
    """Dérivée seconde d²v/du²."""
    return -b**4 / (a**2 * v_de_u(u)**3)


def etat_vehicule(u, du):
    """Renvoie x, y, vx, vy du véhicule et la longueur de câble P1P."""
    x, y = vers_xy(u, v_de_u(u))
    dv = v1(u) * du
    vx = du * np.cos(alpha) - dv * np.sin(alpha)
    vy = du * np.sin(alpha) + dv * np.cos(alpha)
    d1 = np.hypot(x - x1, y - y1)
    return x, y, vx, vy, d1


#############################################################
### ÉTAPE 1 : POSITION INITIALE, ELLIPSE ET POSITION D'ÉQUILIBRE
#############################################################

# Point de la branche inférieure dont l'abscisse vaut x_depart
u_test = np.linspace(-a * 0.99999, a * 0.99999, 200001)
x_test, _ = vers_xy(u_test, v_de_u(u_test))
if not (x_test.min() <= x_depart <= x_test.max()):
    raise ValueError("x_depart est en dehors de l'ellipse")
u_0 = np.interp(x_depart, x_test, u_test)
print(f"Départ : x = {x_depart:.2f} m, y = {vers_xy(u_0, v_de_u(u_0))[1]:.3f} m (u_0 = {u_0:.3f} m)")

# Ellipse complète et point le plus bas (équilibre)
s = np.linspace(0, 2 * np.pi, 10000)
xe, ye = vers_xy(a * np.cos(s), b * np.sin(s))
i_eq = np.argmin(ye)
print(f"Équilibre : x = {xe[i_eq]:.3f} m, y = {ye[i_eq]:.3f} m")


#############################################################
### ÉTAPE 2 : SIMULATION DU MOUVEMENT
#############################################################

def simuler(fd):
    """
    Simule le mouvement du téléphérique (fd = 0 : sans frottement).
    Renvoie le temps, la position u et la vitesse du/dt.
    """
    t = np.arange(0, end, step)
    u = np.empty_like(t)
    du = np.empty_like(t)
    u[0], du[0] = u_0, du_0

    for i in range(len(t) - 1):
        vp, vpp = v1(u[i]), v2(u[i])

        # Équation du mouvement
        ddu = (- vp * vpp / (1 + vp**2) * du[i]**2
               - fd / m * du[i]
               - g * (np.sin(alpha) + vp * np.cos(alpha)) / (1 + vp**2))

        # Méthode d'Euler semi-implicite
        du[i+1] = du[i] + ddu * step
        u[i+1] = u[i] + du[i+1] * step

        # Butée amortie avant P2 : le véhicule s'arrête et y reste
        x_suiv = vers_xy(u[i+1], v_de_u(min(u[i+1], a * 0.99999)))[0]
        if x_suiv >= x_butee or u[i+1] >= a * 0.99999:
            u[i+1:] = u[i]
            du[i+1:] = 0.0
            print(f"  Le véhicule atteint la butée (x = {x_butee} m) à t = {t[i]:.2f} s,"
                  f" à {abs(du[i]) * np.sqrt(1 + v1(u[i])**2):.2f} m/s")
            break

    return t, u, du


#############################################################
### ÉTAPE 3 : GRAPHIQUES
#############################################################

def montrer(titre, xlabel, ylabel, **legende):
    """Titre, axes, légende, grille, puis affichage de la figure en cours."""
    plt.title(titre)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(**legende)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def graphiques(t, u, du, titre):
    x, y, vx, vy, _ = etat_vehicule(u, du)

    # Énergies
    e_pot = m * g * y
    e_cin = 0.5 * m * (vx**2 + vy**2)
    e_tot = e_pot + e_cin

    # Graphique 1 : trajectoire dans le plan vertical
    plt.figure(figsize=(10, 5))
    plt.plot(xe, ye, color="lightgray", label="Ellipse théorique")
    plt.plot(x, y, "b", label="Trajectoire de P")
    plt.plot(x[::100], y[::100], "b+", label="Positions successives")  # 10 par seconde
    plt.plot(x1, y1, "ko", label="Ancrages")
    plt.plot(x2, y2, "ko")
    plt.plot([x1, x[-1], x2], [y1, y[-1], y2], "k--", label="Câble (position finale)")
    plt.text(x1, y1 + 0.2, "P1")
    plt.text(x2, y2 + 0.2, "P2")
    plt.gca().set_aspect("equal")
    montrer(titre + " : trajectoire", "x [m]", "y [m]")

    # Graphique 2 : positions
    plt.figure(figsize=(10, 5))
    plt.plot(t, x, label="Position x(t)")
    plt.plot(t, y, label="Position y(t)")
    montrer(titre + " : positions", "Temps [s]", "Position [m]")

    # Graphique 3 : vitesses
    plt.figure(figsize=(10, 5))
    plt.plot(t, vx, label="Vitesse vx(t)")
    plt.plot(t, vy, label="Vitesse vy(t)")
    montrer(titre + " : vitesses", "Temps [s]", "Vitesse [m/s]")

    # Graphique 4 : énergies
    plt.figure(figsize=(10, 5))
    plt.plot(t, e_pot, label="Énergie potentielle")
    plt.plot(t, e_cin, label="Énergie cinétique")
    plt.plot(t, e_tot, label="Énergie totale")
    montrer(titre + " : énergies", "Temps [s]", "Énergie [J]")

    # Rendement instantané : variations d'énergie sur chaque pas de temps
    dEp, dEc = np.diff(e_pot), np.diff(e_cin)
    t_r, vy_r = t[:-1], vy[:-1]
    eta = np.full_like(t_r, np.nan)
    desc, mont = vy_r < 0, vy_r > 0
    eta[desc] = -dEc[desc] / dEp[desc]    # descente : Ep "entre", Ec "sort"
    eta[mont] = -dEp[mont] / dEc[mont]    # remontée : Ec "entre", Ep "sort"
    # Près de vy = 0 les variations tendent vers 0 : le quotient n'a plus de sens
    eta[np.abs(vy_r) < 0.05] = np.nan

    # Rendement global de la 1re descente : du départ au premier passage au point bas
    k = np.argmax((vy[1:] >= 0) & (vy[:-1] < 0)) + 1
    t_bas = t[k]
    eta_desc = (e_cin[k] - e_cin[0]) / (e_pot[0] - e_pot[k])

    # Graphique 5 : rendement
    plt.figure(figsize=(10, 5))
    plt.plot(t_r, eta, label="Rendement instantané η(t)")
    plt.axhline(eta_desc, color="r", ls="--",
                label=f"Rendement 1re descente = {eta_desc:.3f}")
    plt.axvline(t_bas, color="gray", ls=":",
                label=f"1er passage au point bas (t = {t_bas:.2f} s)")
    plt.ylim(-0.2, 1.2)
    montrer(titre + " : rendement", "Temps [s]", "Rendement η [-]")

    print(f"{titre} : position finale x = {x[-1]:.3f} m, y = {y[-1]:.3f} m")
    print(f"{titre} : rendement de la 1re descente (0 à {t_bas:.2f} s) = {eta_desc:.3f}")


#############################################################
### ÉTAPE 4 : LARGAGE DES CADEAUX PAR LA ROUE À CREUX
#############################################################
#
# Quand P avance, la longueur de câble P1P augmente : c'est exactement
# la longueur de câble qui défile sur la roue. Donc :
#
#     angle de la roue    theta(t) = (P1P(t) - P1P(0)) / R_roue
#     angle du disque     phi(t)   = rapport * theta(t)
#
# Un cadeau tombe quand phi(t) atteint l'angle d'un creux de la roue à cadeaux. Il part avec la
# vitesse du véhicule, de la roue des cadeaux (dh_cadeaux sous le câble),
# puis chute librement.

# positions des maisons : 2,5 ; 4,5 ; 6,5 ; 8,5 ; 10,5 ; 12,5 m
x_maisons = x1 + d_poteau + d_maisons * np.arange(n_maisons)


def point_impact(x, y, vx, vy):
    """Chute libre : temps de chute et abscisse d'arrivée en y = h_maison."""
    y_largage = y - dh_cadeaux
    t_chute = (vy + np.sqrt(vy**2 + 2 * g * (y_largage - h_maison))) / g
    return t_chute, x + vx * t_chute


def concevoir_creux(t, u, du):
    """
    a) CONCEPTION
    Pour chaque maison, cherche l'instant idéal de largage pendant le premier
    aller du véhicule, puis en déduit l'angle du creux sur le disque.
    Renvoie les maisons atteintes, les angles (en degrés) et le rapport.
    """
    x, y, vx, vy, d1 = etat_vehicule(u, du)
    _, x_sol = point_impact(x, y, vx, vy)

    # premier aller : jusqu'à ce que la vitesse du/dt redevienne négative
    retour = np.where((du < 0) & (t > 0.01))[0]
    i_fin = retour[0] if len(retour) > 0 else len(t) - 1

    largages = []      # (numéro de maison, indice de largage)
    for k, xm in enumerate(x_maisons):
        ecart = x_sol[:i_fin] - xm
        idx = np.where(np.sign(ecart[1:]) != np.sign(ecart[:-1]))[0]
        if len(idx) == 0:
            print(f"  Maison {k+1} (x = {xm:.1f} m) : impossible à atteindre"
                  f" pendant le premier aller")
        else:
            largages.append((k, idx[0]))

    # longueur de câble défilée entre le départ et chaque largage [m]
    s = np.array([d1[i] - d1[0] for k, i in largages])

    phi = np.degrees(rapport * s / R_roue)        # angle des creux [deg]
    phi = np.round(phi / precision) * precision   # précision de fabrication
    phi = np.maximum(phi, precision)   # un creux à 0° lâcherait dès le départ

    # Le disque ne doit faire qu'UN SEUL tour sur tout le trajet : on compte
    # tout le câble défilé, jusqu'au point le plus éloigné du véhicule.
    phi_max = np.degrees(rapport * (d1.max() - d1[0]) / R_roue)
    print(f"  Rotation maximale du disque sur tout le trajet : {phi_max:.0f}°")
    if phi_max >= 360:
        print("  ATTENTION : l'engrenage fait plus d'un tour, diminuez le rapport !")

    print("\n  Position des creux sur le disque (angle mesuré depuis le bas,")
    print("  dans le sens opposé à la rotation, au départ du véhicule) :")
    print(f"  {'Maison':>6} {'câble défilé':>13} {'angle':>8} "
          f"{'arc depuis départ':>18} {'écart avec creux préc.':>23}")
    phi_prec = 0.0
    for (k, i), sk, p in zip(largages, s, phi):
        arc = np.radians(p) * R_disque * 100
        ecart_arc = np.radians(p - phi_prec) * R_disque * 100
        print(f"  {k+1:>6} {sk:>11.3f} m {p:>7.1f}° {arc:>15.2f} cm"
              f" {ecart_arc:>20.2f} cm")
        phi_prec = p

    return [k for k, i in largages], phi, rapport


def simuler_largage(t, u, du, maisons, phi_creux, k_rap, titre):
    """
    b) VÉRIFICATION
    Fait tourner le disque avec le mouvement simulé du véhicule et lâche
    un cadeau chaque fois qu'un creux passe en bas.
    """
    x, y, vx, vy, d1 = etat_vehicule(u, du)
    phi = np.degrees(k_rap * (d1 - d1[0]) / R_roue)   # angle du disque

    plt.figure(figsize=(10, 5))
    plt.plot(xe, ye, color="lightgray", label="Ellipse théorique")
    plt.plot(x, y, "b", label="Trajectoire du véhicule")
    plt.plot([x1, x2], [y1, y2], "ko", label="Poteaux")
    plt.text(x1, y1 + 0.2, "P1")
    plt.text(x2, y2 + 0.2, "P2")
    plt.plot(x_maisons, np.full(n_maisons, h_maison), "rs", ms=10, label="Maisons")
    for k, xm in enumerate(x_maisons):
        plt.text(xm, h_maison - 0.5, str(k + 1), ha="center")

    print(f"\n{titre} : vérification du largage avec le disque")
    premiere = True
    for k, p in zip(maisons, phi_creux):
        idx = np.where(phi >= p)[0]       # premier instant où le disque atteint le creux
        if len(idx) == 0:
            print(f"  Creux maison {k+1} : jamais atteint")
            continue
        i = idx[0]

        t_chute, x_sol = point_impact(x[i], y[i], vx[i], vy[i])
        print(f"  Cadeau {k+1} : lâché à t = {t[i]:.3f} s, tombe en"
              f" x = {x_sol:.3f} m (maison en {x_maisons[k]:.1f} m,"
              f" écart {100*(x_sol - x_maisons[k]):+.1f} cm)")

        tc = np.linspace(0, t_chute, 100)
        plt.plot(x[i] + vx[i] * tc, y[i] - dh_cadeaux + vy[i] * tc - g * tc**2 / 2,
                 "g", lw=1, label="Trajectoire des cadeaux" if premiere else None)
        plt.plot(x[i], y[i] - dh_cadeaux, "go", ms=4,
                 label="Points de largage" if premiere else None)
        premiere = False

    plt.axhline(0, color="saddlebrown", lw=1)
    plt.gca().set_aspect("equal")
    plt.ylim(-1, 6)
    montrer(titre + " : largage par la roue à creux", "x [m]", "y [m]",
            loc="upper center", ncol=3, fontsize=8)


#############################################################
### ÉTAPE 5 : DIAGRAMMES DE PHASE
#############################################################

def diagramme_phase(u, du, titre):
    """
    Vitesse en fonction de la position :
      - à gauche : (u, du/dt), le long de l'axe de l'ellipse
      - à droite : (v, dv/dt), perpendiculairement à cet axe
    Une spirale qui se resserre montre l'amortissement dû au frottement.
    """
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, nom, pos, vit, couleur in [(axs[0], "u", u, du, "tab:blue"),
                                       (axs[1], "v", v_de_u(u), v1(u) * du, "tab:orange")]:
        ax.plot(pos, vit, color=couleur, label=f"({nom}, d{nom})")
        ax.plot(pos[0], vit[0], "go", label="départ")
        ax.set_xlabel(f"{nom} [m]")
        ax.set_ylabel(f"d{nom}/dt [m/s]")
        ax.legend()
        ax.grid(True)
    fig.suptitle(titre + " : diagrammes de phase")
    fig.tight_layout()
    plt.show()


#############################################################
### ÉTAPE 6 : MESURES TRACKER
#############################################################
# Colonnes du fichier Tracker : t [s]  x [m]  y [m]  v [m/s]  a [m/s²]
# (v et a sont les NORMES de la vitesse et de l'accélération)

def lire_tracker(nom, n_col=5):
    """
    Lit un export Tracker. Contrairement à np.loadtxt, accepte les lignes
    incomplètes ou trop longues : on garde les n_col premières valeurs et on
    complète par nan ce qui manque. Les lignes non numériques sont ignorées.
    """
    lignes = []
    with open(nom, encoding="utf-8", errors="ignore") as fichier:
        for ligne in fichier:
            try:
                valeurs = [float(mot) for mot in ligne.replace(",", ".").split()[:n_col]]
            except ValueError:
                continue                       # en-tête, texte : on saute
            if valeurs:
                lignes.append(valeurs + [np.nan] * (n_col - len(valeurs)))
    return np.array(lignes).T                  # une ligne par grandeur


def rms(simule, mesure):
    """Écart quadratique moyen entre deux tableaux de même taille."""
    return np.sqrt(np.mean((simule - mesure)**2))


def comparer_tracker(t, u, du):
    te, xe_mes, ye_mes, ve_mes, ae_mes = lire_tracker(fichier_tracker)

    # Résultats simulés : normes de la vitesse et de l'accélération
    x_s, y_s, vx_s, vy_s, _ = etat_vehicule(u, du)
    v_s = np.hypot(vx_s, vy_s)
    a_s = np.hypot(np.gradient(vx_s, t), np.gradient(vy_s, t))

    # Mesures : passage du repère Tracker (origine = départ) au repère du montage
    x_m = x_s[0] + sens_x * (xe_mes - xe_mes[0])
    y_m = y_s[0] + (ye_mes - ye_mes[0])

    ok = np.isfinite(ve_mes)
    print("\nComparaison simulation / Tracker (RMS sur la durée de la mesure)")
    print(f"  position x : {rms(np.interp(te, t, x_s), x_m):.3f} m")
    print(f"  position y : {rms(np.interp(te, t, y_s), y_m):.3f} m")
    print(f"  vitesse    : {rms(np.interp(te[ok], t, v_s), ve_mes[ok]):.3f} m/s")

    fig, axs = plt.subplot_mosaic([["A", "B"], ["C", "C"]], figsize=(12, 8))

    for cle, sim, mes, nom, ylabel in [("A", v_s, ve_mes, "Tracker", "vitesse |v| [m/s]"),
                                       ("B", a_s, ae_mes, "Tracker (bruité)", "accélération |a| [m/s²]")]:
        axs[cle].plot(t, sim, label="simulation")
        axs[cle].plot(te, mes, ".", ms=4, label=nom)
        axs[cle].set_xlabel("t [s]")
        axs[cle].set_ylabel(ylabel)
        axs[cle].set_xlim(te[0], 4)
    axs["B"].set_ylim(0, 30)   # coupe le pic de la butée (arrêt instantané du véhicule)

    axs["C"].plot(x_s, y_s, label="simulation")
    axs["C"].plot(x_m, y_m, ".", ms=4, label="Tracker")
    axs["C"].set_aspect("equal")
    axs["C"].set_xlabel("x [m]")
    axs["C"].set_ylabel("y [m]")

    for ax in axs.values():
        ax.legend()
        ax.grid(True)
    fig.suptitle("Simulation et mesures Tracker")
    fig.tight_layout()
    plt.show()


#############################################################
### PROGRAMME PRINCIPAL : SIMULATION AVEC FROTTEMENT
#############################################################

t, u, du = simuler(fd=fd)

graphiques(t, u, du, "Avec frottement")

print("\nConception du disque à creux")
maisons, phi_creux, k_rap = concevoir_creux(t, u, du)
simuler_largage(t, u, du, maisons, phi_creux, k_rap, "Avec frottement")

diagramme_phase(u, du, "Avec frottement")

comparer_tracker(t, u, du)
