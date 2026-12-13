import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
import math



data=pd.read_csv('/Users/malo/WorkMines/UE14/Ajaccio/G_clearsky_alt.csv', sep=";")

G_cs = data["G_clearsky_h(W/m2)"].to_numpy()     #c'est le GHI clear sky avec les paramètres du cours de Cyril Voyant'
h_sol = data["h_sol(deg)"].to_numpy()


data=pd.read_csv('/Users/malo/WorkMines/UE14/Ajaccio/GLO_ajaccio.txt', sep=";")

G_reel= data.iloc[:, 2].to_numpy()/0.36
G_cs=np.array([G_cs[i%len(G_cs)] for i in range(len(G_reel))])
h_sol=np.array([h_sol[i%len(h_sol)] for i in range(len(G_reel))])


h_sol_training=h_sol[:8*8760]
h_sol_valid=h_sol[8*8760:9*8760]
h_sol_test=h_sol[9*8760:]

G_reel_training=G_reel[:8*8760]
G_reel_valid=G_reel[8*8760:9*8760]
G_reel_test=G_reel[9*8760:]

G_cs_training=G_cs[:8*8760]
G_cs_valid=G_cs[8*8760:9*8760]
G_cs_test=G_cs[9*8760:]

CSI_training=G_reel[:8*8760]-G_cs[:8*8760]
CSI_validation=G_reel[8*8760:9*8760]-G_cs[8*8760:9*8760]
CSI_test=G_reel[9*8760:]-G_cs[9*8760:]
CSI=G_reel-G_cs


avg_CSI=np.mean(CSI)
print(avg_CSI)
#moyenne éloignée de 0, on centre pour prédire des variations et ne pas être influencé par une partie constante

avg_CSI_training=np.mean(CSI_training)
CSI_training_centered=CSI_training-avg_CSI_training
CSI_validation_centered=CSI_validation-avg_CSI_training
CSI_test_centered=CSI_test-avg_CSI_training
CSI_centered = CSI - avg_CSI_training


## tracé CSI
nb_heures=72
plt.figure()
plt.plot([i for i in range(nb_heures)], CSI_test[-100:-100+nb_heures])
plt.xlabel('heures')
plt.ylabel('CSI en Wh/m^2')
plt.show()
##PACF


from statsmodels.graphics.tsaplots import plot_pacf

fig, ax = plt.subplots(figsize=(12, 5))

plot_pacf(CSI_centered, lags=15, method='ywm', ax=ax)

plt.xlabel("Retard (lag)")
plt.ylabel("PACF")
plt.title("PACF du CSI centré")
plt.grid()
plt.show()
#On penche vers p=2

##AR(p) : apprentissage et erreur




def prevision_ar(train, data_to_pred, G_cs_to_pred, p, avg, rules=True, h_sol_to_pred=None):
    # Chaque ligne contient p prix passés, du plus récent au plus ancien
    X = []
    y = []
    for t in range(p, len(train)):
        # Avec cette ligne on récupère les p valeurs qui précédent la position t
        X.append(train[t-p:t])
        y.append(train[t])

    X = np.array(X)
    y = np.array(y)

    # On apprend les coefficients avec la méthode des moindres carrés
    #W =np.linalg.lstsq(X, y, rcond=None)[0]
    Xt=np.transpose(X)
    bloc1=np.linalg.inv(np.dot(Xt,X))
    bloc2=np.dot(Xt,y)
    W=np.dot(bloc1,bloc2)

    previsions=[]
    # On parcourt uniquement les positions de validation :
    for t in range(p,len(data_to_pred)):
        X_test =data_to_pred[t-p:t]
        prediction =avg + np.dot(W, X_test) + G_cs_to_pred[t]

        if rules:
            prediction=max(0, prediction)
            if h_sol_to_pred[t]<3: predicition=0

        previsions.append(prediction)
    return np.array(previsions)  #renvoie la valeur de GHI prédite sur les données de test, reconstruit avec la moyenne du CSi et le G_cs et avec les règles ou non



def nRMSE(trueValues,predictedValues):
    trueValues, predictedValues = np.array(trueValues), np.array(predictedValues)
    error = predictedValues - trueValues #on définit ici et = x̂t − xt
    return np.sqrt(np.mean(error**2))


tab_nRMSE=[]
tab_p=np.arange(1,12,1)
for p in tab_p:
    tab_nRMSE.append(nRMSE(G_reel_valid[p:], prevision_ar(CSI_training_centered,CSI_validation_centered, G_cs_valid, p, avg_CSI_training, rules=True, h_sol_to_pred=h_sol_valid) ))
plt.figure()
plt.plot(tab_p, tab_nRMSE)
plt.show()

#À priori à nouveau, on prend p=2

##Tracé prédictions/mesures en 2007

p=2
pred=prevision_ar(CSI_training_centered, CSI_test_centered, G_cs_test, p, avg_CSI_training, rules=False, h_sol_to_pred=h_sol_test)

reel= G_reel_test[p:]

plt.figure()
plt.plot(pred[100:172], label='GHI prediction AR(2)')
plt.plot(reel[100:172], label='GHI réel')
plt.legend()
plt.xlabel('heures')
plt.ylabel('GHI en Wh/m^2')
plt.show()


##Fonctions d'analyse et de prédiction

def persistance(mesures, h):
    res=mesures[:-1]  #prédit aux instants [1:] le GHI
    res=np.where(res<0,0,res)
    res=np.where(h[1:]<3,0,res)
    return res

def SP(mesures, G_clear_sky, h):
    res=mesures[:-1] - G_clear_sky[:-1] + G_clear_sky[1:]  #prédit aux instants [1:]
    res=np.where(res<0,0,res)
    res=np.where(h[1:]<3,0,res)
    return res

def nmbe(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 100 * np.mean(erreurs) / np.mean(mesures)


def nmae(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 100 * np.mean(np.abs(erreurs)) / np.mean(mesures)


def nrmse(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 100 * np.sqrt(np.mean(erreurs ** 2)) / np.mean(mesures)


def r2(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 1 - np.sum(erreurs ** 2) / np.sum(
        (mesures - np.mean(mesures)) ** 2)


def nice_sigma(mesures, previsions, previsions_persistance):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    previsions_persistance = np.asarray(previsions_persistance)

    erreurs =previsions- mesures
    erreurs_persistance= previsions_persistance - mesures

    rapports= []

    for k in [1, 2, 3]:
        erreur_modele =np.mean(np.abs(erreurs) ** k) ** (1 / k)
        erreur_reference =np.mean(np.abs(erreurs_persistance) ** k)** (1 / k)

        rapports.append(erreur_modele / erreur_reference)

    return np.mean(rapports)

def bilan_erreurs(mesures, previsions, previsions_persistance):
    return {
        "nMBE (%)": nmbe(mesures, previsions),
        "nMAE (%)": nmae(mesures, previsions),
        "nRMSE (%)": nrmse(mesures, previsions),
        "R2": r2(mesures, previsions),
        "NICE_sigma": nice_sigma(
            mesures, previsions, previsions_persistance)}


##

G_persistance=persistance(G_reel, h_sol)
G_SP=SP(G_reel, G_cs, h_sol)
p=2
G_ar=prevision_ar(CSI_training_centered, CSI_centered, G_cs, p, avg_CSI_training, rules=True, h_sol_to_pred=h_sol)


print("Pour la persistance :")
print(bilan_erreurs(G_reel[1:], G_persistance, G_persistance))
print("")
print("Pour la smart persistance :")
print(bilan_erreurs(G_reel[1:], G_SP, G_persistance))
print()
print("Pour le ar(2) :")
bilan_erreurs(G_reel[p:], G_ar, G_persistance[p-1:])




















