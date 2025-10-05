# -*- coding: utf-8 -*-
# PyTorch MLP para clasificación binaria (CONFIRMED vs FALSE POSITIVE)
# Basado en tu flujo original con XGBoost, pero agregando imputación y escalado.

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ============ 1) Reproducibilidad y dispositivo ============

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {DEVICE}")

# ============ 2) Carga y preparación del dataset ============

df = pd.read_csv("./data/con_nulos.csv")

# Eliminamos columnas como en tu código original
cols_to_drop = ['koi_pdisposition', 'kepid', 'koi_score', 'koi_fpflag_ss', 'koi_fpflag_co']
#cols_to_drop = ['koi_pdisposition', 'kepid', 'koi_score']
cols_to_drop = [c for c in cols_to_drop if c in df.columns]  # por si alguna no está
df = df.drop(columns=cols_to_drop)

# Separar candidatos y datos de entrenamiento (solo CONFIRMED/FALSE POSITIVE)
candidates = df[df['koi_disposition'] == 'CANDIDATE'].copy()
train_data = df[df['koi_disposition'] != 'CANDIDATE'].copy()

# Mapear etiquetas: CONFIRMED -> 1, FALSE POSITIVE -> 0
train_data['koi_disposition'] = train_data['koi_disposition'].astype(str).str.strip()
train_data['koi_disposition'] = train_data['koi_disposition'].apply(lambda x: 1 if x == 'CONFIRMED' else 0)

# Features y target
X = train_data.drop(columns='koi_disposition')
y = train_data['koi_disposition'].astype(int)

# Asegurar que todas las columnas de X sean numéricas
# (Si hay categóricas, aquí habría que hacer one-hot encoding)
non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
if len(non_numeric) > 0:
    raise ValueError(
        f"Se detectaron columnas no numéricas en X: {non_numeric}. "
        "Codifícalas (one-hot) o elimínalas antes de entrenar."
    )

# Split estratificado
X_train_df, X_test_df, y_train_np, y_test_np = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

feature_names = X_train_df.columns.tolist()

# Imputación y escalado (fit SOLO en entrenamiento)
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_np = imputer.fit_transform(X_train_df)
X_train_np = scaler.fit_transform(X_train_np)

X_test_np = imputer.transform(X_test_df)
X_test_np = scaler.transform(X_test_np)

# Tensors
X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
y_train_t = torch.tensor(y_train_np.values, dtype=torch.float32).view(-1, 1)

X_test_t = torch.tensor(X_test_np, dtype=torch.float32)
y_test_t = torch.tensor(y_test_np.values, dtype=torch.float32).view(-1, 1)

# DataLoaders
BATCH_SIZE = 256
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_test_t,  y_test_t),  batch_size=BATCH_SIZE, shuffle=False)

# ============ 3) Definición del modelo ============

class MLP(nn.Module):
    def __init__(self, in_features: int, hidden: list[int] = [128, 64], dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))  # salida logit
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # logits (sin sigmoid)

in_features = X_train_t.shape[1]
model = MLP(in_features=in_features, hidden=[128, 64], dropout=0.2).to(DEVICE)
print(model)

# Pérdida con peso positivo para manejar desbalanceo
num_pos = (y_train_np == 1).sum()
num_neg = (y_train_np == 0).sum()
pos_weight_value = float(num_neg) / float(num_pos) if num_pos > 0 else 1.0
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Optimizador y scheduler
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# ============ 4) Entrenamiento con early stopping ============

class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.0, path="best_model.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.path = path
        self.best_state = None

    def step(self, val_loss, model):
        improved = (self.best_loss - val_loss) > self.min_delta
        if improved:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(self.best_state, self.path)
        else:
            self.counter += 1
        return improved

early_stopping = EarlyStopping(patience=20, min_delta=1e-4, path="best_mlp_kepler.pth")

def evaluate(loader):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            all_logits.append(logits.cpu())
            all_targets.append(yb.cpu())
    avg_loss = total_loss / len(loader.dataset)
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).float()
    acc = (preds.eq(targets)).float().mean().item()
    return avg_loss, acc, probs.numpy().ravel(), preds.numpy().ravel(), targets.numpy().ravel()

EPOCHS = 200
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    val_loss, val_acc, _, _, _ = evaluate(val_loader)
    scheduler.step(val_loss)

    print(f"Época {epoch:03d}: TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | ValAcc={val_acc:.4f}")

    improved = early_stopping.step(val_loss, model)
    if not improved and early_stopping.counter >= early_stopping.patience:
        print("Early stopping activado.")
        break

# Cargar el mejor estado
best_state = torch.load("best_mlp_kepler.pth", map_location=DEVICE)
model.load_state_dict(best_state)

# ============ 5) Evaluación en Test ============

test_loss, test_acc, test_probs, test_preds, test_targets = evaluate(val_loader)
print(f"\nResultados en Test -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}\n")

print("Classification Report:")
print(classification_report(
    test_targets.astype(int),
    test_preds.astype(int),
    target_names=["FALSE POSITIVE", "CONFIRMED"]
))

cm = confusion_matrix(test_targets.astype(int), test_preds.astype(int))
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["FALSE POSITIVE", "CONFIRMED"],
            yticklabels=["FALSE POSITIVE", "CONFIRMED"])
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de Confusión - MLP PyTorch")
plt.tight_layout()
#plt.show()

# ============ 6) Predicción sobre un candidato concreto ============

if len(candidates) > 13:
    candidato = candidates.iloc[13].copy()
    # Tomar solo las columnas de features en el mismo orden
    # Convertir a DataFrame de una fila para compatibilidad con transform()
    X_candidato_df = pd.DataFrame([candidato[feature_names].values], columns=feature_names)

    # Imputación y escalado con los objetos FIT del entrenamiento
    X_candidato_np = imputer.transform(X_candidato_df)
    X_candidato_np = scaler.transform(X_candidato_np)

    X_candidato_t = torch.tensor(X_candidato_np, dtype=torch.float32).to(DEVICE)
    model.eval()
    with torch.no_grad():
        logit = model(X_candidato_t)
        prob = torch.sigmoid(logit).item()
        pred = int(prob >= 0.5)

    if pred == 1:
        print("El candidato es probablemente CONFIRMED")
    else:
        print("El candidato es probablemente FALSE POSITIVE")

    print(f"Probabilidades: [P(FALSE POSITIVE)={1-prob:.4f}, P(CONFIRMED)={prob:.4f}]")
else:
    print("No data")
