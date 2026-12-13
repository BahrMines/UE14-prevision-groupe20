import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
import math



data=pd.read_csv('/Users/malo/WorkMines/UE14/Ajaccio/G_clearsky_h.csv', sep=";")

G_cs = data["G_clearsky_h(W/m2)"].to_numpy()
h_sol = data["h_sol(deg)"].to_numpy()


data=pd.read_csv('/Users/malo/WorkMines/UE14/Ajaccio/GLO_ajaccio.txt', sep=";")

G_reel= data.iloc[:, 2].to_numpy()/0.36
G_cs=np.array([G_cs[i%len(G_cs)] for i in range(len(G_reel))])




CSI_training=G_reel[:8*8760]-G_cs[:8*8760]

CSI_validation=G_reel[8*8760:9*8760]-G_cs[8*8760:9*8760]

CSI_test=G_reel[9*8760:]-G_cs[9*8760:]

CSI=G_reel-G_cs


avg_CSI=np.mean(CSI)
print(avg_CSI)
#moyenne éloignée de 0, on centre pour prédire des variations et ne pas être influencé par une partie constante

CSI_centered = CSI - avg_CSI
avg_CSI_training=np.mean(CSI_training)
CSI_training_centered=CSI_training-avg_CSI_training
CSI_validation_centered=CSI_validation-avg_CSI_training
CSI_test_centered=CSI_test-avg_CSI_training



## tracé CSI
nb_heures=72
plt.figure()
plt.plot([i for i in range(nb_heures)], CSI_centered[-10000:-10000+nb_heures])
plt.xlabel('heures')
plt.ylabel('CSI_centered en W/m^2')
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




def prevision_ar(train, data_test, p, avg, positif=True):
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
    W =np.linalg.lstsq(X, y, rcond=None)[0]


    previsions=[]
    # On parcourt uniquement les positions de validation :
    for t in range(p,len(data_test)):
        X_test =data_test[t-p:t]
        prediction =avg + np.dot(W, X_test)
        if positif:
            prediction =max(0, prediction)
        previsions.append(prediction)

    return np.array(previsions)  #renvoie la valeur prédite sur les données de test, reconstruite avec la moy



def nRMSE(trueValues,predictedValues):
    trueValues, predictedValues = np.array(trueValues), np.array(predictedValues)
    error = predictedValues - trueValues #on définit ici et = x̂t − xt
    return np.sqrt(np.mean(error**2))


tab_nRMSE=[]
tab_p=np.arange(1,100,1)
for p in tab_p:
    tab_nRMSE.append(nRMSE(CSI_validation[p:], prevision_ar(CSI_training_centered,CSI_validation_centered, p, avg_CSI_training)))
plt.figure()
plt.plot(tab_p, tab_nRMSE)
plt.show()















