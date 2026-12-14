"""Etape 4 du sujet final : ameliorations des modeles (au moins 3, dont 6.1).

Evolutions testees ici :
  6.1  ELM optimise : grille (L, lambda) + 50 initialisations, reglage sur la
       validation 2006, une seule mesure sur le test 2007 (OBLIGATOIRE)
  6.3  Differenciation : on prevoit d(t) = CSI(t) - CSI(t-1), puis on integre
  6.4  Variables calendaires sin/cos ajoutees aux entrees de l'ELM
  6.5  GHI brut centre, SANS ciel clair
  6.6  Fenetre glissante (rolling training) pour l'AR

Protocole strict : les hyperparametres sont choisis sur la validation 2006 ;
le test 2007 n'est mesure qu'une seule fois, a la fin, pour le modele retenu.
Toutes les metriques sont calculees sur le test 2007, heures de jour (h >= 3).
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# On reutilise les fonctions communes ecrites UNE SEULE FOIS dans Fonctions/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Fonctions"))
from fonctions_prevision import (
    I_TRAIN, N_AN,
    charger_donnees, construire_xy, elm_train, elm_pred,
    appliquer_regles, bilan, DOSSIER_FIGURES, DOSSIER_TABLEAUX,
)

P = 2  # ordre AR retenu a l'etape 2

# ============================ Donnees communes ============================
G_reel, G_cs, h_sol = charger_donnees()
N = len(G_reel)
CSI = G_reel - G_cs
avg_CSI = np.mean(CSI[I_TRAIN])
CSI_c = CSI - avg_CSI
sd_CSI = np.std(CSI[I_TRAIN])

X, y, _ = construire_xy(CSI_c, P)      # X[i] : p retards, predit la cible t = i+1
Xn = X / sd_CSI                          # entrees normalisees

cibles_train = np.arange(P, 8 * N_AN)    # cibles dont l'apprentissage est en 1998-2005
lignes_train = cibles_train - P          # lignes de X associees
cibles_valid = np.arange(8 * N_AN, 9 * N_AN)
cibles_test = np.arange(9 * N_AN, 10 * N_AN)
jour_valid = h_sol[cibles_valid] >= 3
jour_test = h_sol[cibles_test] >= 3

# References pour NICE (persistance) et SS (smart persistence), sur tout le domaine
pred_P = appliquer_regles(np.concatenate([[0.0], G_reel[:-1]]), h_sol)
pred_SP = appliquer_regles(np.concatenate([[0.0], G_reel[:-1] - G_cs[:-1] + G_cs[1:]]), h_sol)

DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
resultats = []  # lignes du tableau des evolutions


def enregistrer(evolution, modele, pred, nrmse_val, param, t_train, retenue):
    """Mesure le modele UNE SEULE FOIS sur le test 2007 (heures de jour) et
    ajoute la ligne au tableau des evolutions."""
    te = cibles_test[jour_test]
    m = G_reel[te]
    b = bilan(m, pred[te], pred_P[te], pred_SP[te])
    ligne = {
        "evolution": evolution, "modele": modele,
        "nRMSE_val_%": nrmse_val, "nRMSE_test_%": b["nRMSE_%"],
        "NICE_test": b["NICE"], "nMBE_test_%": b["nMBE_%"],
        "param": param, "temps_apprentissage_s": round(t_train, 3),
        "retenue": retenue,
    }
    resultats.append(ligne)
    print(f"{evolution} | {modele} : nRMSE val {nrmse_val:.2f} % -> test {b['nRMSE_%']:.2f} % "
          f"(NICE {b['NICE']:.3f}, nMBE {b['nMBE_%']:.2f} %)", flush=True)


def pred_elm_full(Xin, L, lam, seed, avg, g_cs_ref):
    """Entraine un ELM sur l'apprentissage et renvoie le GHI prevu (avec regles)
    pour toutes les cibles [P, N-1]."""
    t0 = time.perf_counter()
    W_in, b, beta = elm_train(Xin, y, lignes_train, L, lam, seed)
    t_train = time.perf_counter() - t0
    cibles = np.arange(P, N)
    yhat = elm_pred(Xin, cibles, W_in, b, beta)
    pred = np.zeros(N)
    pred[P:] = appliquer_regles(yhat + avg + g_cs_ref[cibles], h_sol[cibles])
    return pred, t_train


def nrmse_val_elm(Xin, L, lam, seed, avg, g_cs_ref):
    """nRMSE (jour) sur la validation 2006 d'un ELM (reglage des hyperparametres)."""
    W_in, b, beta = elm_train(Xin, y, lignes_train, L, lam, seed)
    yhat = elm_pred(Xin, cibles_valid, W_in, b, beta)
    f = appliquer_regles(yhat + avg + g_cs_ref[cibles_valid], h_sol[cibles_valid])
    m = G_reel[cibles_valid[jour_valid]]
    return 100 * np.sqrt(np.mean((f[jour_valid] - m) ** 2)) / np.mean(m)


# ============================ 6.1 ELM optimise ============================
print("=== 6.1 Optimisation de l'ELM (grille L x lambda, 3 graines/case) ===", flush=True)
Ls = [5, 10, 20, 50, 100, 200, 500]
lambdas = 10.0 ** np.arange(-6, 3)  # 1e-6 .. 1e2
# Lignes de X pour la validation (cible t -> ligne t-P)
rows_valid = cibles_valid - P
Xv = Xn[rows_valid]
m_val = G_reel[cibles_valid[jour_valid]]
E = np.zeros((len(Ls), len(lambdas)))
for iL, L in enumerate(Ls):
    for s in (1, 2, 3):
        # H ne depend que de (L, seed) : on le calcule UNE FOIS, puis on reutilise
        # HTH et H'y pour tous les lambda (le ridge ne change que la diagonale)
        rng = np.random.default_rng(s)
        W_in = rng.standard_normal((Xn.shape[1], L))
        b = rng.standard_normal(L)
        H_tr = np.column_stack([np.ones(len(lignes_train)), np.tanh(Xn[lignes_train] @ W_in + b)])
        HTH = H_tr.T @ H_tr
        HTy = H_tr.T @ y[lignes_train]
        H_va = np.column_stack([np.ones(len(rows_valid)), np.tanh(Xv @ W_in + b)])
        for il, lam in enumerate(lambdas):
            beta = np.linalg.solve(HTH + lam * np.eye(L + 1), HTy)
            f = appliquer_regles(H_va @ beta + avg_CSI + G_cs[cibles_valid], h_sol[cibles_valid])
            E[iL, il] += 100 * np.sqrt(np.mean((f[jour_valid] - m_val) ** 2)) / np.mean(m_val) / 3
    print(f"L={L:4d} : meilleur lambda={lambdas[np.argmin(E[iL])]:.0e}, nRMSE val {E[iL].min():.2f} %", flush=True)

Emin = E.min(axis=1)
iL = int(np.where(Emin <= 1.005 * Emin.min())[0][0])  # parcimonie : plus petit L a 0,5 % du meilleur
il = int(np.argmin(E[iL]))
L_opt, lam_opt = Ls[iL], lambdas[il]
print(f"Grille -> L = {L_opt}, lambda = {lam_opt:.0e} (nRMSE val {E[iL, il]:.2f} %)", flush=True)

# Recherche de candidats : 50 initialisations a (L, lambda) fixes, choix sur validation
Nc = 50
err = np.array([nrmse_val_elm(Xn, L_opt, lam_opt, s, avg_CSI, G_cs) for s in range(1, Nc + 1)])
s_best = int(np.argmin(err)) + 1
print(f"50 candidats : moy {err.mean():.2f} % | ecart-type {err.std():.2f} | min {err.min():.2f} % (seed {s_best}) | max {err.max():.2f} %", flush=True)

pred_ELM_opt, t_train = pred_elm_full(Xn, L_opt, lam_opt, s_best, avg_CSI, G_cs)
enregistrer("6.1 ELM optimise", f"ELM L={L_opt} lambda={lam_opt:.0e} seed={s_best}", pred_ELM_opt,
             err.min(), f"{L_opt + 1} param appris", t_train, "oui")

plt.figure(figsize=(7, 4))
plt.plot(Ls, Emin, "o-")
plt.xlabel("nombre de neurones L")
plt.ylabel("nRMSE validation 2006 (%)")
plt.title("6.1 : meilleur lambda pour chaque L (validation 2006)")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ELM_grille_L.png", dpi=110)
plt.close()

plt.figure(figsize=(7, 4))
plt.plot(np.arange(1, Nc + 1), err, "o")
plt.xlabel("initialisation s")
plt.ylabel("nRMSE validation 2006 (%)")
plt.title(f"6.1 : dispersion des {Nc} initialisations (L={L_opt}, lambda={lam_opt:.0e})")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ELM_50_initialisations.png", dpi=110)
plt.close()

# ============================ 6.3 Differenciation ============================
print("=== 6.3 Differenciation ===", flush=True)
d = np.concatenate([[0.0], np.diff(CSI_c)])       # d(t) = CSI_c(t) - CSI_c(t-1)
Xd, yd, _ = construire_xy(d, P)
Xdn = Xd / np.std(d[I_TRAIN])


def pred_diff_elm(L, lam, seed):
    """ELM sur la serie differenciee, puis integration : CSI(t) = CSI(t-1) + dhat(t)."""
    t0 = time.perf_counter()
    W_in, b, beta = elm_train(Xdn, yd, lignes_train, L, lam, seed)
    t_train = time.perf_counter() - t0
    cibles = np.arange(P, N)
    dhat = elm_pred(Xdn, cibles, W_in, b, beta)
    csi_pred = np.zeros(N)
    csi_pred[P:] = CSI_c[P - 1: N - 1] + dhat    # CSI_c(t-1) connu a t : causalite respectee
    pred = appliquer_regles(csi_pred + avg_CSI + G_cs, h_sol)
    # nRMSE validation (jour) pour le reglage
    dhat_v = elm_pred(Xdn, cibles_valid, W_in, b, beta)
    csi_v = CSI_c[cibles_valid - 1] + dhat_v
    f_v = appliquer_regles(csi_v + avg_CSI + G_cs[cibles_valid], h_sol[cibles_valid])
    m_v = G_reel[cibles_valid[jour_valid]]
    nrmse_v = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
    return pred, nrmse_v, t_train


pred_diff, nrmse_diff_val, t_diff = pred_diff_elm(L_opt, lam_opt, s_best)
enregistrer("6.3 Differenciation", f"ELM diff L={L_opt}", pred_diff, nrmse_diff_val,
             f"{L_opt + 1} param appris", t_diff, "a discuter")

# ============================ 6.4 Variables calendaires sin/cos ============================
print("=== 6.4 Sin/cos (heure, jour de l'annee) ===", flush=True)
t = np.arange(P, N)                            # ligne i de X -> heure cible t = i + P
hr = t % 24
jd = (t // 24) % 365
CAL = np.column_stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
                       np.sin(2 * np.pi * jd / 365), np.cos(2 * np.pi * jd / 365)])
Xc = np.column_stack([Xn, CAL])                    # entrees augmentees
t0 = time.perf_counter()
W_in, b, beta = elm_train(Xc, y, lignes_train, L_opt, lam_opt, s_best)
t_cal = time.perf_counter() - t0
yhat = elm_pred(Xc, np.arange(P, N), W_in, b, beta, p=P)  # p explicite : Xc a p+4 colonnes
pred_cal = np.zeros(N)
pred_cal[P:] = appliquer_regles(yhat + avg_CSI + G_cs[P:], h_sol[P:])
# nRMSE validation (jour)
yhat_v = elm_pred(Xc, cibles_valid, W_in, b, beta, p=P)
f_v = appliquer_regles(yhat_v + avg_CSI + G_cs[cibles_valid], h_sol[cibles_valid])
m_v = G_reel[cibles_valid[jour_valid]]
nrmse_cal_val = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
enregistrer("6.4 Sin/cos", f"ELM L={L_opt} + sin/cos", pred_cal, nrmse_cal_val,
             f"{L_opt + 5} param appris", t_cal, "a discuter")

# ============================ 6.5 GHI brut, sans ciel clair ============================
print("=== 6.5 GHI brut centre, sans ciel clair ===", flush=True)
mean_GHI_train = np.mean(G_reel[I_TRAIN])
GHI_c = G_reel - mean_GHI_train
Xg, yg, _ = construire_xy(GHI_c, P)
Xgn = Xg / np.std(GHI_c[I_TRAIN])
# AR(2) sur GHI brut
t0 = time.perf_counter()
Xt = Xg[lignes_train]
w = np.linalg.solve(Xt.T @ Xt, Xt.T @ yg[lignes_train])
t_ar_brut = time.perf_counter() - t0
cibles = np.arange(P, N)
pred_brut_ar = np.zeros(N)
pred_brut_ar[P:] = appliquer_regles(Xg[cibles - P] @ w + mean_GHI_train, h_sol[cibles])
# nRMSE validation
f_v = appliquer_regles(Xg[cibles_valid - P] @ w + mean_GHI_train, h_sol[cibles_valid])
m_v = G_reel[cibles_valid[jour_valid]]
nrmse_brut_ar_val = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
enregistrer("6.5 GHI brut", f"AR({P}) sans ciel clair", pred_brut_ar, nrmse_brut_ar_val,
             f"{P} param appris", t_ar_brut, "a discuter")
# ELM sur GHI brut (meme L/lambda/seed optimises en 6.1)
t0 = time.perf_counter()
W_in, b, beta = elm_train(Xgn, yg, lignes_train, L_opt, lam_opt, s_best)
t_elm_brut = time.perf_counter() - t0
yhat = elm_pred(Xgn, cibles, W_in, b, beta)
pred_brut_elm = np.zeros(N)
pred_brut_elm[P:] = appliquer_regles(yhat + mean_GHI_train, h_sol[cibles])
yhat_v = elm_pred(Xgn, cibles_valid, W_in, b, beta)
f_v = appliquer_regles(yhat_v + mean_GHI_train, h_sol[cibles_valid])
nrmse_brut_elm_val = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
enregistrer("6.5 GHI brut", f"ELM L={L_opt} sans ciel clair", pred_brut_elm, nrmse_brut_elm_val,
             f"{L_opt + 1} param appris", t_elm_brut, "a discuter")

# ============================ 6.6 Fenetre glissante (rolling AR) ============================
print("=== 6.6 Fenetre glissante (rolling training, AR) ===", flush=True)
LAM_R = 1e-3  # ridge de la mise a jour en ligne


def rolling_ar(Wf, cibles_range):
    """AR(p) re-estime a chaque heure sur les Wf dernieres cibles connues.
    Mise a jour en ligne de A = X'X + lambda*I et c = X'y (pas de recalcul complet)."""
    t0 = time.perf_counter()
    debut = cibles_range[0]
    # fenetre initiale : les Wf cibles precedant le debut de la plage
    rows0 = np.arange(debut - Wf - P, debut - P)  # lignes X des cibles [debut-Wf, debut-1]
    A = X[rows0].T @ X[rows0] + LAM_R * np.eye(P)
    c = X[rows0].T @ y[rows0]
    pred = np.zeros(N)
    for t in cibles_range:
        wr = np.linalg.solve(A, c)
        pred[t] = X[t - P] @ wr + avg_CSI + G_cs[t]
        # la cible t devient observee : on ajoute sa ligne et on retire la plus ancienne
        r_new = t - P
        r_old = t - Wf - P
        A += np.outer(X[r_new], X[r_new]) - np.outer(X[r_old], X[r_old])
        c += X[r_new] * y[r_new] - X[r_old] * y[r_old]
    pred = appliquer_regles(pred, h_sol)
    return pred, time.perf_counter() - t0


# Choix de W sur la validation 2006, mesure unique sur le test 2007 ensuite
W_mois = 730
candidats_W = {"1 mois": W_mois, "3 mois": 3 * W_mois, "6 mois": 6 * W_mois,
              "1 an": 8760, "2 ans": 2 * 8760}
val_W = {}
for nom, Wf in candidats_W.items():
    pred_w, _ = rolling_ar(Wf, cibles_valid)
    f = pred_w[cibles_valid[jour_valid]]
    m = G_reel[cibles_valid[jour_valid]]
    val_W[nom] = 100 * np.sqrt(np.mean((f - m) ** 2)) / np.mean(m)
    print(f"W = {nom} : nRMSE val {val_W[nom]:.2f} %", flush=True)
W_opt_nom = min(val_W, key=val_W.get)
pred_roll, t_roll = rolling_ar(candidats_W[W_opt_nom], cibles_test)
enregistrer("6.6 Fenetre glissante", f"AR({P}) rolling W={W_opt_nom}", pred_roll,
             val_W[W_opt_nom], f"{P} param appris", t_roll, "a discuter")

# ============================ Tableau des evolutions ============================
tab = pd.DataFrame(resultats)
fichier = DOSSIER_TABLEAUX / "Tableau_GHI_evolutions.csv"
tab.to_csv(fichier, sep=";", index=False)
print(f"\nTableau des evolutions enregistre : {fichier}")
print(tab.to_string(index=False))

# Figure : profil du meilleur modele (6.1) vs SP vs mesure, 3 jours d'ete 2007
tranche = cibles_test[24 * 190: 24 * 190 + 72]
plt.figure(figsize=(11, 4))
plt.plot(tranche - 9 * N_AN, G_reel[tranche], "k-", label="GHI mesuré")
plt.plot(tranche - 9 * N_AN, pred_ELM_opt[tranche], label="ELM optimise (6.1)")
plt.plot(tranche - 9 * N_AN, pred_SP[tranche], "--", label="Smart persistence")
plt.xlabel("heure dans le test 2007")
plt.ylabel("GHI (Wh/m²)")
plt.title("Etape 4 : ELM optimise vs smart persistence, 3 jours d'ete 2007")
plt.legend()
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ELM_optimise_vs_SP_2007.png", dpi=110)
plt.close()
print(f"Figure enregistree : {DOSSIER_FIGURES / 'ELM_optimise_vs_SP_2007.png'}")
