"""Fonctions communes pour la prevision du GHI a Ajaccio (sujet final UE14).

Conventions d'index (identiques dans tous les scripts GHI) :
- les series ont N = 96 360 lignes (11 ans x 8 760 h, 1998-2008) ;
- decoupage chronologique strict du sujet final :
    apprentissage 1998-2005 : indices [0, 8*8760[
    validation    2006       : indices [8*8760, 9*8760[
    test          2007       : indices [9*8760, 10*8760[   (mesure une seule fois, a la fin)
    2008                       : inutilise
- une "prevision pour l'heure cible t" est stockee a l'indice t ;
- regles communes a tous les modeles : 0 la nuit (h_sol < 3 deg a l'heure
  cible) et jamais de valeur negative.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# --- Chemins relatifs au depot ---
DOSSIER_PROJET = Path(__file__).resolve().parent.parent
FICHIER_GHI = DOSSIER_PROJET / "Solis_model" / "GLO_ajaccio.txt"
FICHIER_CIEL_CLAIR = DOSSIER_PROJET / "Solis_model" / "G_clearsky_h.csv"  # version finale (zone/w/aod optimaux)
DOSSIER_FIGURES = DOSSIER_PROJET / "Resultats" / "figures" / "GHI"
DOSSIER_TABLEAUX = DOSSIER_PROJET / "Resultats" / "tableaux"

N_AN = 8760                       # heures par an (pas de 29 fevrier)
I_TRAIN = slice(0, 8 * N_AN)      # 1998-2005
I_VALID = slice(8 * N_AN, 9 * N_AN)   # 2006
I_TEST = slice(9 * N_AN, 10 * N_AN)    # 2007


def charger_donnees():
    """Charge le GHI mesure et le ciel clair, ce dernier repete sur les 11 ans.

    Retourne (G_reel, G_cs, h_sol), trois vecteurs de longueur 96 360 :
    G_reel en Wh/m^2 (le fichier est en J/cm^2, d'ou la division par 0,36),
    G_cs le GHI ciel clair en Wh/m^2, h_sol la hauteur solaire en degres.
    """
    cs = pd.read_csv(FICHIER_CIEL_CLAIR, sep=";")
    g_cs_1an = cs["G_clearsky_h(W/m2)"].to_numpy()
    h_1an = cs["h_sol(deg)"].to_numpy()

    ghi = pd.read_csv(FICHIER_GHI, sep=";")
    g_reel = ghi.iloc[:, 2].to_numpy() / 0.36  # J/cm^2/h -> Wh/m^2

    n = len(g_reel)
    repeter = lambda v: np.array([v[i % len(v)] for i in range(n)])
    return g_reel, repeter(g_cs_1an), repeter(h_1an)


# ---------------------------------------------------------------------
# Metriques (m = mesure, f = prevision, fp = persistance, fsp = smart persistence)
# Toutes normalisees par la moyenne de la mesure, en % sauf R2 et SS.
# ---------------------------------------------------------------------

def rmse(m, f):
    return float(np.sqrt(np.mean((np.asarray(f) - np.asarray(m)) ** 2)))


def nmbe(m, f):
    # biais : > 0 si le modele surestime en moyenne
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.mean(f - m) / np.mean(m)


def nmae(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.mean(np.abs(f - m)) / np.mean(m)


def nrmse(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.sqrt(np.mean((f - m) ** 2)) / np.mean(m)


def r2(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 1 - np.sum((f - m) ** 2) / np.sum((m - np.mean(m)) ** 2)


def nice(m, f, fp):
    # moyenne pour k = 1, 2, 3 de Lk(modele) / Lk(persistance simple) ; < 1 = mieux que la persistance
    m, f, fp = np.asarray(m), np.asarray(f), np.asarray(fp)
    out = 0.0
    for k in (1, 2, 3):
        out += (np.mean(np.abs(f - m) ** k) ** (1 / k)) / (np.mean(np.abs(fp - m) ** k) ** (1 / k))
    return out / 3


def ss(m, f, fsp):
    # score de competence vs smart persistence : > 0 si mieux que la SP
    return 1 - rmse(m, f) / rmse(m, fsp)


def bilan(m, f, fp, fsp):
    """Les 6 metriques du sujet sur un jeu d'heures donne."""
    return {
        "nMBE_%": nmbe(m, f),
        "nMAE_%": nmae(m, f),
        "nRMSE_%": nrmse(m, f),
        "R2": r2(m, f),
        "NICE": nice(m, f, fp),
        "SS": ss(m, f, fsp),
    }


def appliquer_regles(f, h_sol_cible):
    """Deux regles communes : 0 si h < 3 deg a l'heure cible, jamais negatif."""
    return np.maximum(np.asarray(f, dtype=float), 0.0) * (np.asarray(h_sol_cible) >= 3)


# ---------------------------------------------------------------------
# Construction des entrees/sorties et modeles
# ---------------------------------------------------------------------

def construire_xy(serie, p):
    """Construit X et y pour un modele a p retards sur `serie` (longueur N).

    Ligne i (pour i de p-1 a N-2) : X[i] = [serie[i], serie[i-1], ..., serie[i-p+1]]
    (du plus recent au plus ancien), y[i] = serie[i+1].
    La ligne i predit donc l'heure cible t = i+1.
    """
    serie = np.asarray(serie, dtype=float)
    n = len(serie)
    idx = np.arange(p - 1, n - 1)  # indices de lignes ; cible t = i+1 dans [p, N-1]
    X = np.lib.stride_tricks.sliding_window_view(serie, p)[idx - (p - 1)]
    X = X[:, ::-1]  # plus recent en premier
    y = serie[idx + 1]
    return X, y, idx + 1  # idx + 1 = heures cibles t associees a chaque ligne


def prevision_ar(X, y, cibles, lignes_train, p, avg, g_cs, h_sol, lam=0.0):
    """AR(p) par moindres carres (ridge si lam > 0) appris sur `lignes_train`.

    Retourne pred[t] pour t dans `cibles` : yhat + avg + G_cs(t), avec les deux regles.
    """
    Xt = X[lignes_train]
    yt = y[lignes_train]
    if lam == 0:
        w = np.linalg.solve(Xt.T @ Xt, Xt.T @ yt)  # MCO (equivalent a lstsq, plus stable)
    else:
        w = np.linalg.solve(Xt.T @ Xt + lam * np.eye(p), Xt.T @ yt)  # ridge
    f = X[cibles - p] @ w + avg + g_cs[cibles]  # ligne X de la cible t = indice t-p ; recoloration G_cs(t)
    return appliquer_regles(f, h_sol[cibles])


def elm_train(Xn, y, lignes_train, L, lam, seed):
    """ELM : poids d'entree W_in et biais b tires au hasard (seed) puis figes ;
    seuls les poids de sortie beta sont appris (pseudo-inverse si lam=0, ridge sinon).
    """
    rng = np.random.default_rng(seed)
    W_in = rng.standard_normal((Xn.shape[1], L))
    b = rng.standard_normal(L)
    H = np.column_stack([np.ones(len(lignes_train)), np.tanh(Xn[lignes_train] @ W_in + b)])
    if lam == 0:
        beta = np.linalg.pinv(H) @ y[lignes_train]          # ELM de base (Moore-Penrose)
    else:
        beta = np.linalg.solve(H.T @ H + lam * np.eye(L + 1), H.T @ y[lignes_train])  # ELM ridge
    return W_in, b, beta


def elm_pred(Xn, cibles, W_in, b, beta, p=None):
    """Sortie de l'ELM pour les lignes dont la cible est dans `cibles`.

    La ligne de X associee a la cible t est l'indice t - p (p = nombre de
    retards, PAS le nombre de colonnes de Xn : celui-ci peut etre plus grand
    si des entrees supplementaires (ex. sin/cos) ont ete ajoutees).
    """
    if p is None:
        p = Xn.shape[1]
    H = np.column_stack([np.ones(len(cibles)), np.tanh(Xn[cibles - p] @ W_in + b)])
    return H @ beta
