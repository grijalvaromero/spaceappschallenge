# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1) Rutas y utilidades
# -----------------------------
CSV_PATH = "./data/con_nulos.csv"
EMB_DIR = "./outputs_gnn"  # carpeta donde guardaste emb_planet_{split}.csv e index_map correspondientes

def load_all_embeddings(emb_dir: str) -> pd.DataFrame:
    """
    Carga y concatena embeddings guardados por split (train/val/test), agregando la columna
    'planet_index_original' a partir de los archivos *_index_map.csv. Devuelve un DataFrame con:
      columns = ['emb_0', 'emb_1', ..., 'emb_{d-1}', 'planet_index_original']
    """
    dfs = []
    for split in ["train", "val", "test"]:
        emb_path = os.path.join(emb_dir, f"emb_planet_{split}.csv")
        map_path = os.path.join(emb_dir, f"emb_{split}_index_map.csv")
        if not (os.path.exists(emb_path) and os.path.exists(map_path)):
            print(f"[AVISO] No se encontró {emb_path} o {map_path}. Se omitirá el split '{split}'.")
            continue

        emb = pd.read_csv(emb_path)
        idxmap = pd.read_csv(map_path)

        if "planet_index_original" not in idxmap.columns:
            raise ValueError(f"El archivo {map_path} debe contener la columna 'planet_index_original'.")

        if len(emb) != len(idxmap):
            raise ValueError(f"Longitudes no coinciden entre {emb_path} y {map_path}.")

        # Renombrar columnas de embeddings a emb_0, emb_1, ...
        emb_cols = [f"emb_{i}" for i in range(emb.shape[1])]
        emb.columns = emb_cols
        emb["planet_index_original"] = idxmap["planet_index_original"].astype(int)
        dfs.append(emb)

    if not dfs:
        raise FileNotFoundError(
            f"No se pudieron cargar embeddings desde {emb_dir}. "
            f"Asegúrate de haber ejecutado el script de la GNN y de que existan los CSV."
        )

    all_emb = pd.concat(dfs, ignore_index=True)

    # En caso de duplicados (no debería), nos quedamos con el primero
    all_emb = all_emb.drop_duplicates(subset=["planet_index_original"], keep="first").reset_index(drop=True)
    return all_emb

# -----------------------------
# 2) Cargar dataset y unir embeddings
# -----------------------------
df = pd.read_csv(CSV_PATH)

# Conservamos el índice original de fila para poder unir con los embeddings
df = df.reset_index().rename(columns={"index": "planet_index_original"})

# Cargar embeddings GNN y unir por planet_index_original
all_emb = load_all_embeddings(EMB_DIR)
df = df.merge(all_emb, on="planet_index_original", how="left")

# Rellenar NaN SOLO en embeddings con 0 (si algún nodo no obtuvo embedding, p. ej., si no quedó en ningún subgrafo)
emb_cols = [c for c in df.columns if c.startswith("emb_")]
if emb_cols:
    df[emb_cols] = df[emb_cols].fillna(0.0)

# -----------------------------
# 3) Replicar tu limpieza de columnas
# -----------------------------
cols_to_drop = ['koi_pdisposition','kepid','koi_score','koi_fpflag_ss','koi_fpflag_co']
cols_to_drop = [c for c in cols_to_drop if c in df.columns]  # por si alguna no existe
df = df.drop(columns=cols_to_drop)

# -----------------------------
# 4) Preparar splits (como en tu script)
# -----------------------------
# Mantener candidatos para predicción
candidates = df[df['koi_disposition'] == 'CANDIDATE'].copy()

# Conjunto de entrenamiento: eliminar CANDIDATE
train_data = df[df['koi_disposition'] != 'CANDIDATE'].copy()
df_final = pd.concat([train_data, candidates], ignore_index=True)
df_final.to_csv('./data/final.csv',index=False)

# Mapear etiquetas: CONFIRMED -> 1, else -> 0
train_data['koi_disposition'] = train_data['koi_disposition'].astype(str).str.strip()
train_data['koi_disposition'] = train_data['koi_disposition'].apply(lambda x: 1 if x == 'CONFIRMED' else 0)



# Features y target
# Nota: excluimos 'planet_index_original' para no introducir ID-based leakage
exclude_cols = ['koi_disposition', 'planet_index_original']
X = train_data.drop(columns=[c for c in exclude_cols if c in train_data.columns])
y = train_data['koi_disposition'].astype(int)

# Split aleatorio estratificado (igual que tu flujo original)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
y_test = y_test.astype(int)

# -----------------------------
# 5) XGBoost + evaluación
# -----------------------------
clf = XGBClassifier(
    n_estimators=60,
    learning_rate=0.01,
    max_depth=2,
    random_state=42,
    eval_metric="logloss"
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test).astype(int)

print("Tipo de y_pred:", type(y_pred))
print("dtype interno:", y_pred.dtype)
print("Valores únicos:", np.unique(y_pred))
print("Primeros 20 valores:", y_pred[:20])

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["FALSE POSITIVE", "CONFIRMED"]))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["FALSE POSITIVE", "CONFIRMED"],
            yticklabels=["FALSE POSITIVE", "CONFIRMED"])
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de Confusión - XGB con Embeddings GNN")
plt.tight_layout()
plt.show()

# -----------------------------
# 6) Predicción para un candidato concreto (incluye embeddings)
# -----------------------------
if len(candidates) > 13:
    candidato = candidates.iloc[13]

    # Las columnas del modelo incluyen emb_*; tomamos exactamente las columnas usadas en X_train
    # Rellenamos NaN con 0 en esas columnas (en caso de que el candidato no tenga embedding)
    x_cols = X_train.columns
    # Aseguramos que existan todas las columnas en el candidato; si falta alguna (p. ej. por one-hot), la creamos con 0
    missing_cols = [c for c in x_cols if c not in candidates.columns]
    if missing_cols:
        # Creamos las columnas faltantes con 0 en todo el DataFrame candidates para evitar errores
        for c in missing_cols:
            candidates[c] = 0.0
        # Volvemos a tomar el candidato con las columnas añadidas
        candidato = candidates.iloc[13]

    X_candidato = candidato[x_cols].fillna(0.0).values.reshape(1, -1)

    pred = int(clf.predict(X_candidato)[0])  # 0 o 1
    prob = clf.predict_proba(X_candidato)[0]  # [P(0), P(1)]

    if pred == 1:
        print("\nEl candidato es probablemente CONFIRMED")
    else:
        print("\nEl candidato es probablemente FALSE POSITIVE")

    print("Probabilidades:", prob)
else:
    print("\nNo hay suficientes filas en 'candidates' para usar el índice 13.")