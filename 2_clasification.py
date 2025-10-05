import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
import seaborn as sns
import numpy as np
import joblib

df = pd.read_csv("./data/con_nulos.csv")
df=df.drop(['koi_pdisposition','kepid','koi_score','koi_fpflag_ss','koi_fpflag_co'],axis=1)

candidates = df[df['koi_disposition'] == 'CANDIDATE']
train_data = df[df['koi_disposition'] != 'CANDIDATE']
train_data.loc[:, 'koi_disposition'] = train_data.apply(lambda row: 1 if row['koi_disposition'].strip() == 'CONFIRMED' else 0, axis=1)

X = train_data.drop(columns='koi_disposition')
y = train_data['koi_disposition'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y  )

#print(train_data['koi_disposition'].unique())
#print(y_test.unique())
y_test = y_test.astype(int)

clf = XGBClassifier(
    n_estimators=60,
    learning_rate=0.01,
    max_depth=2,
    #subsample=0.8,
    #colsample_bytree=0.8,
    random_state=42,
    
    eval_metric="logloss"
)


clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_pred = y_pred.astype(int)
print("Tipo de y_pred:", type(y_pred))
print("dtype interno:", y_pred.dtype)
print("Valores únicos:", np.unique(y_pred))
print("Primeros 20 valores:", y_pred[:20])


joblib.dump({
    'model': clf,
    'columns': X.columns.tolist()
}, './final/models/simple.pkl')

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

# 2. Reporte de Clasificación (Precisión, Recall, F1-score por clase)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["FALSE POSITIVE", "CONFIRMED"]))



candidato = candidates.iloc[13]

# Nos quedamos solo con las features usadas en el entrenamiento
X_candidato = candidato[X_train.columns].values.reshape(1, -1)

pred = clf.predict(X_candidato)[0]  # devuelve 0 o 1
prob = clf.predict_proba(X_candidato)[0]  # probabilidad por clase

if pred == 1:
    print("El candidato es probablemente CONFIRMED")
else:
    print("El candidato es probablemente FALSE POSITIVE")

print("Probabilidades:", prob)
