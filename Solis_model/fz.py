import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Mini-projet : Prévision frugale de la ressource solaire
# Mines Paris - PSL, UE14
# ============================================================

# ---------------- Paramètres ----------------
FICHIER_MESURE = "GLO_ajaccio.txt"   # format : station;AAAAMMJJHH;GLO(J/cm2/h);
ANNEE_VALID = "2005"                 # dernière année d'apprentissage
# GLO Météo-France en J/cm² sur l'heure écoulée -> W/m²
# 1 J/cm² / 3600 s = 1e4 J/m² / 3600 s = 2,778 W/m²
FACTEUR_J_CM2_H_TO_W_M2 = 1e4 / 3600

PHI = np.deg2rad(41.92)              # latitude d'Ajaccio (°N)
ALTITUDE = 5.0                       # altitude en m (à vérifier)
ESC = 1367.0                         # constante solaire (W/m²)
N_JOUR, N_H = 365, 24
N_TOT = N_JOUR * N_H                 # 8760 heures
W_INIT, AOD_INIT = 0.5, 0.15         # valeurs initiales (eau en cm, aod)
JOUR_ETE, JOUR_HIVER = 196, 15       # 15 juillet et 15 janvier

# Coefficients de Solis par zone (annexe A / étape 6)
PARAM = {
    1: dict(a1=0.34694, b1=0.56603, c1=1.19044, d1=0.03731, e1=1.07856, f1=0.0082, g1=0.04082,
            a4=-1.1895, b4=-0.0618, c4=-0.0105, d4=-0.269, e4=-0.0439, f4=-0.0083, g4=-0.0117, h4=-0.0912,
            a5=-0.0185, b5=0.24449, c5=-0.2477, d5=0.3748),
    2: dict(a1=0.8445, b1=0.409209, c1=1.288, d1=0.01, e1=1.075, f1=0.01, g1=0.027,
            a4=-1.42, b4=-0.09, c4=-0.01, d4=-0.26, e4=-0.05, f4=-0.01, g4=-0.02, h4=-0.07,
            a5=-0.02, b5=0.385, c5=-0.39, d5=0.374),
    3: dict(a1=0.2714, b1=0.614, c1=1.181, d1=0.043, e1=1.079, f1=0.008, g1=0.044,
            a4=-1.13, b4=-0.06, c4=-0.01, d4=-0.27, e4=-0.04, f4=-0.01, g4=-0.01, h4=-0.09,
            a5=-0.02, b5=0.228, c5=-0.24, d5=0.374),
}

# ============================================================
# Lecture des mesures
# ============================================================
def lire_ghi(fichier):
    """Renvoie (dates, GHI en W/m²) pour toutes les lignes valides."""
    dates, vals = [], []
    with open(fichier, encoding="latin-1") as f:
        for ligne in f:
            p = ligne.strip().split(";")
            if len(p) < 3 or not p[1].strip() or not p[2].strip():
                continue
            dates.append(p[1].strip())
            vals.append(float(p[2]))
    return np.array(dates), np.array(vals) * FACTEUR_J_CM2_H_TO_W_M2

dates, ghi_all = lire_ghi(FICHIER_MESURE)
mask_val = np.char.startswith(dates, ANNEE_VALID)
mes_valid = ghi_all[mask_val]
assert mes_valid.size == N_TOT, f"Attendu {N_TOT} heures, obtenu {mes_valid.size}"
print(f"Année {ANNEE_VALID} : de {dates[mask_val][0]} à {dates[mask_val][-1]} ({mes_valid.size} h)")

# ============================================================
# Étapes 1 à 3 : angles journaliers et horaires
# ============================================================
j = np.arange(1, N_JOUR + 1)
E0_j = 1 + 0.033 * np.cos(2 * np.pi * j / 365)            # (r0/r)^2
delta_j = np.deg2rad(23.45 * np.sin(2 * np.pi * (284 + j) / 365))

i_h = np.arange(1, N_H + 1)
omega_1 = np.deg2rad((i_h - 12.5) * 15)                    # angle horaire, 24 valeurs

# Vecteurs horaires 365x24 : index k = (jour-1)*24 + (heure-1)
E0_h = np.repeat(E0_j, N_H)
delta_h = np.repeat(delta_j, N_H)
omega_h = np.tile(omega_1, N_JOUR)

fig, ax = plt.subplots(3, 1, figsize=(9, 8))
ax[0].plot(j, E0_j); ax[0].set_title("Étape 1 : (r0/r)² (sans unité)"); ax[0].set_xlabel("jour")
ax[1].plot(j, np.rad2deg(delta_j)); ax[1].set_title("Étape 1 : déclinaison (°)"); ax[1].set_xlabel("jour")
ax[2].plot(i_h, np.rad2deg(omega_1), "o-"); ax[2].set_title("Étape 2 : angle horaire (°)"); ax[2].set_xlabel("heure")
plt.tight_layout(); plt.savefig("etape1_2.png", dpi=110); plt.close()

# ============================================================
# Étape 4 : hauteur solaire h (°) sur 8760 heures
# ============================================================
sin_h = np.sin(PHI) * np.sin(delta_h) + np.cos(PHI) * np.cos(delta_h) * np.cos(omega_h)
h_sol = np.rad2deg(np.arcsin(np.clip(sin_h, -1, 1)))

plt.figure(figsize=(10, 4))
plt.plot(h_sol[:24 * 7]); plt.title("Étape 4 : hauteur solaire, 7 premiers jours (°)")
plt.xlabel("heure"); plt.ylabel("h (°)"); plt.tight_layout(); plt.savefig("etape4_hauteur.png", dpi=110); plt.close()

# ============================================================
# Étape 5 : rayonnement hors atmosphère H0 (négatif -> 0)
# ============================================================
H0 = np.maximum(E0_h * ESC * sin_h, 0.0)

plt.figure(figsize=(10, 4))
plt.plot(H0[:24 * 7]); plt.title("Étape 5 : H0, 7 premiers jours (W/m²)")
plt.xlabel("heure"); plt.ylabel("H0 (W/m²)"); plt.tight_layout(); plt.savefig("etape5_H0.png", dpi=110); plt.close()

# ============================================================
# Étape 6 : modèle de ciel clair Solis
# ============================================================
LN_PP0 = -ALTITUDE / (288 * 29.263)                        # ln(p/p0)

def ghi_modele(zone, w, aod):
    """GHI ciel clair (W/m²) sur les 8760 heures de l'année."""
    p = PARAM[zone]
    lw = np.log(w)
    I0p = H0 * (p["a1"] * w**p["b1"] * aod**2 + p["c1"] * w**p["d1"] * aod + p["e1"] * w**p["f1"]) \
          + p["g1"] * LN_PP0
    tau = -((p["a4"] + p["b4"] * lw + p["c4"] * lw**2) * aod
            + (p["d4"] + p["e4"] * lw + p["f4"] * lw**2)
            + (p["g4"] * w + p["h4"]) * LN_PP0)
    g = p["a5"] * lw + (p["b5"] * aod**2 + p["c5"] * aod + p["d5"])
    s = np.maximum(sin_h, 1e-6)
    G = I0p * np.exp(-tau / s**g)
    G = np.where(h_sol < 3, 0.0, G)                        # nuit : h < 3°
    return np.maximum(G, 0.0)

def tracer_jour(jour, titre, nom):
    k = slice((jour - 1) * 24, jour * 24)
    plt.figure(figsize=(9, 4))
    for z in (1, 2, 3):
        plt.plot(ghi_modele(z, W_INIT, AOD_INIT)[k], "--", label=f"modèle zone {z}")
    plt.plot(mes_valid[k], "k-o", label=f"mesure {ANNEE_VALID}")
    plt.title(titre); plt.xlabel("heure"); plt.ylabel("GHI (W/m²)")
    plt.legend(); plt.tight_layout(); plt.savefig(nom, dpi=110); plt.close()

tracer_jour(JOUR_ETE, f"Étape 6 : journée d'été {ANNEE_VALID} (w={W_INIT}, aod={AOD_INIT})", "etape6_ete.png")
tracer_jour(JOUR_HIVER, f"Étape 6 : journée d'hiver {ANNEE_VALID}", "etape6_hiver.png")

# ============================================================
# Étape 7 : nMAE annuelle par zone
# ============================================================
def nmae(model, mes):
    return 100 * np.mean(np.abs(model - mes)) / np.mean(mes)

erreurs_zone = {}
for z in (1, 2, 3):
    erreurs_zone[z] = nmae(ghi_modele(z, W_INIT, AOD_INIT), mes_valid)
    alerte = "  -> erreur importante (> 30 %)" if erreurs_zone[z] > 30 else ""
    print(f"Zone {z} : nMAE = {erreurs_zone[z]:.2f} %{alerte}")

zone_opt = min(erreurs_zone, key=erreurs_zone.get)
print(f"Meilleure zone : {zone_opt}")

# ============================================================
# Étape 8 : sensibilité de la nMAE à w et aod (analyse seulement)
# Les paramètres de référence restent ceux de l'énoncé (w = 0,5 cm, aod = 0,15) :
# on ne les ajuste pas sur la mesure, car la minimisation absorbe les nuages
# dans le ciel clair.
# ============================================================
ws = np.round(np.arange(0.01, 10.0 + 1e-9, 0.01), 2)
aods = np.round(np.arange(0.01, 1.0 + 1e-9, 0.01), 2)

err_w = np.array([nmae(ghi_modele(zone_opt, w, AOD_INIT), mes_valid) for w in ws])
err_aod = np.array([nmae(ghi_modele(zone_opt, W_INIT, a), mes_valid) for a in aods])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ws, err_w); ax[0].axvline(W_INIT, ls="--", c="r")
ax[0].set_title(f"Sensibilité nMAE à w (aod = {AOD_INIT}, zone {zone_opt})"); ax[0].set_xlabel("w (cm)"); ax[0].set_ylabel("nMAE (%)")
ax[1].plot(aods, err_aod); ax[1].axvline(AOD_INIT, ls="--", c="r")
ax[1].set_title(f"Sensibilité nMAE à aod (w = {W_INIT}, zone {zone_opt})"); ax[1].set_xlabel("aod"); ax[1].set_ylabel("nMAE (%)")
plt.tight_layout(); plt.savefig("etape8_sensibilite.png", dpi=110); plt.close()

print(f"Sensibilité : nMAE(w) entre {err_w.min():.1f} % et {err_w.max():.1f} % ; "
      f"nMAE(aod) entre {err_aod.min():.1f} % et {err_aod.max():.1f} %")
print(f"Paramètres de référence retenus : w = {W_INIT} cm, aod = {AOD_INIT}")

# ============================================================
# Étape 9 : GHI ciel clair de référence et diagnostic CSI
# ============================================================
G_clearsky_h = ghi_modele(zone_opt, W_INIT, AOD_INIT)

csi_diff = mes_valid - G_clearsky_h
day_mask = h_sol >= 3
print(f"Diagnostic CSI : moyenne GHI = {mes_valid.mean():.1f} W/m², "
      f"moyenne ciel clair = {G_clearsky_h.mean():.1f} W/m², "
      f"biais GHI - Gcs = {csi_diff.mean():+.1f} W/m²")
print(f"Heures de jour où GHI > ciel clair : {np.mean(mes_valid[day_mask] > G_clearsky_h[day_mask]) * 100:.1f} %")

np.savez("G_clearsky_h.npz", G_clearsky_h=G_clearsky_h, h_sol=h_sol)
np.savetxt("G_clearsky_h.csv", np.column_stack([G_clearsky_h, h_sol]),
           delimiter=";", header="G_clearsky_h(W/m2);h_sol(deg)", comments="")
print("Fichiers enregistrés : G_clearsky_h.npz et G_clearsky_h.csv")