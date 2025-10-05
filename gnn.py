# -*- coding: utf-8 -*-
"""
GNN heterogénea para KOIs (Kepler) con:
 - Vecindad espacial (star-star)
 - Ephemeris-like (planet-planet entre estrellas cercanas y conjunción de período/época)
 - Semi-supervisado (CONFIRMED vs FALSE POSITIVE), CANDIDATE como unlabeled
 - Split por grupos (kepid) sin fuga de info (subgrafos por split)
 - Exporta embeddings de planeta para fusionar con modelo tabular

Autor: Ing. Luis
"""

import os
import math
import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.neighbors import BallTree  # para vecindad espacial (haversine)
from sklearn.metrics.pairwise import haversine_distances


# PyTorch Geometric
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, TransformerConv
from torch_geometric.utils import remove_self_loops

# =========================
# Configuración general
# =========================

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.backends.mps.is_available():
  DEVICE = torch.device("mps")
  print("Dispositivo usado: PARA MAC")
elif torch.cuda.is_available():
  DEVICE = torch.device("cuda")
  print("Dispositivo usado: GPU con CUDA")
else:
  DEVICE = torch.device("cpu")
  print("Dispositivo usado: CPU")


CSV_PATH = "./data/con_nulos.csv"   # ruta a tu CSV
SAVE_DIR = "./outputs_gnn"
os.makedirs(SAVE_DIR, exist_ok=True)

# Umbrales para aristas
ANGULAR_RADIUS_ARCSEC_NEIGHBOR = 120.0   # Vecindad espacial star-star y filtro ephemeris [arcsec]
EPHEMERIS_MAX_REL_PERIOD_DIFF = 0.005    # |Pi - Pj| / min(Pi, Pj) <= 0.5%
EPHEMERIS_MAX_EPOCH_DIFF_HOURS = 3.0     # ΔT0 (plegada) <= 3 horas

# Arquitectura / entrenamiento
HIDDEN_DIM = 32
DROPOUT = 0.3
EPOCHS = 120
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 15

# =========================
# Utilidades matemáticas
# =========================

ARCSEC_PER_RAD = 206264.806
DEG2RAD = math.pi / 180.0
BKJD_TO_BJD_OFFSET = 2454833.0



from utils import angular_separation_arcsec, folded_epoch_diff_hours

# =========================
# Carga y preparación
# =========================

print(f"Usando dispositivo: {DEVICE}")

df = pd.read_csv(CSV_PATH)
df=df.drop(['koi_pdisposition','koi_score','koi_fpflag_ss','koi_fpflag_co'],axis=1)

# Determina columnas presentes de interés (algunas pueden faltar según versión del CSV)
star_feat_cols = [c for c in [
    "ra","dec","koi_steff","koi_slogg","koi_smet","koi_srad","koi_smass","koi_sage",
    "koi_kepmag","koi_gmag","koi_rmag","koi_imag","koi_zmag","koi_jmag","koi_hmag","koi_kmag"
] if c in df.columns]

planet_feat_cols = [c for c in [
    "koi_period","koi_time0","koi_time0bk","koi_eccen","koi_longp","koi_impact",
    "koi_duration","koi_ingress","koi_depth","koi_ror","koi_srho","koi_prad",
    "koi_sma","koi_incl","koi_teq","koi_insol","koi_dor",
    "koi_max_sngle_ev","koi_max_mult_ev","koi_model_snr",
    "koi_count","koi_num_transits","koi_bin_oedp_sig","koi_model_dof","koi_model_chisq"
] if c in df.columns]

# Mantén filas con kepid y disposición válida
assert "kepid" in df.columns, "La columna 'kepid' es necesaria."
assert "koi_disposition" in df.columns, "La columna 'koi_disposition' es necesaria."
assert "ra" in df.columns and "dec" in df.columns, "Se requieren 'ra' y 'dec'."

# Prepara estrellas (únicas por kepid)
stars_df = df.drop_duplicates("kepid").reset_index(drop=True)
stars_df = stars_df[["kepid"] + star_feat_cols]

# Prepara planetas/KOIs: todas las filas
planets_df = df.copy()

# Etiquetas (binarias) en nodos planeta: CONFIRMED=1, FALSE POSITIVE=0, CANDIDATE=-1 (unlabeled)
label_map = {"CONFIRMED": 1, "FALSE POSITIVE": 0}
labels_raw = planets_df["koi_disposition"].astype(str).str.strip()
y_planet = labels_raw.map(label_map).fillna(-1).astype(int).values

# T0 unificado en BJD
if "koi_time0" in planets_df.columns:
    T0_bjd = planets_df["koi_time0"].astype(float)
else:
    T0_bjd = pd.Series([np.nan]*len(planets_df))

if "koi_time0bk" in planets_df.columns:
    T0_bkjd = planets_df["koi_time0bk"].astype(float)
    # Si falta koi_time0, usa koi_time0bk + offset; si ambos existen y uno es NaN, usa el otro.
    T0_bjd = T0_bjd.fillna(T0_bkjd + BKJD_TO_BJD_OFFSET)



planets_df["T0_BJD"] = T0_bjd

# Mapa de kepid -> índice de estrella
kepid2star = {int(k): i for i, k in enumerate(stars_df["kepid"].astype(int).values)}
host_star_index = planets_df["kepid"].astype(int).map(kepid2star).values

# =========================
# Imputación y escalado
# =========================

# Estrellas
imp_star = SimpleImputer(strategy="median")
scl_star = StandardScaler()
X_star = imp_star.fit_transform(stars_df[star_feat_cols].astype(float))
X_star = scl_star.fit_transform(X_star)

# Planetas
imp_planet = SimpleImputer(strategy="median")
scl_planet = StandardScaler()
X_planet = imp_planet.fit_transform(planets_df[planet_feat_cols].astype(float))
X_planet = scl_planet.fit_transform(X_planet)

# Periodos (días) y T0 (BJD) como arrays auxiliares
P_days = planets_df["koi_period"].astype(float).values if "koi_period" in planets_df.columns else np.full(len(planets_df), np.nan)
T0_days = planets_df["T0_BJD"].astype(float).values

# Coordenadas estelares en radianes para BallTree (lat=dec, lon=ra)
stars_ra_deg = stars_df["ra"].astype(float).values
stars_dec_deg = stars_df["dec"].astype(float).values
coords_rad = np.column_stack((np.deg2rad(stars_dec_deg), np.deg2rad(stars_ra_deg)))
tree = BallTree(coords_rad, metric='haversine')

radius_rad = (ANGULAR_RADIUS_ARCSEC_NEIGHBOR / ARCSEC_PER_RAD)

# =========================
# Construcción del grafo
# =========================

data_full = HeteroData()

# Nodos
data_full["star"].x = torch.tensor(X_star, dtype=torch.float32)
data_full["planet"].x = torch.tensor(X_planet, dtype=torch.float32)

# Aristas star -> planet (host) y planet -> star (reverse)
star_indices = host_star_index.astype(int)
planet_indices = np.arange(len(planets_df), dtype=int)
edge_sp = torch.tensor(np.vstack([star_indices, planet_indices]), dtype=torch.long)
edge_ps = torch.tensor(np.vstack([planet_indices, star_indices]), dtype=torch.long)
data_full["star", "hosts", "planet"].edge_index = edge_sp
data_full["planet", "hosted_by", "star"].edge_index = edge_ps

# Aristas planet <-> planet intra-KEPID (completo, bidireccional)
pp_src, pp_dst = [], []
for k, grp in planets_df.groupby("kepid").groups.items():
    idx = np.array(list(grp), dtype=int)
    if len(idx) > 1:
        a = np.repeat(idx, len(idx)-1)
        b = np.concatenate([np.delete(idx, i) for i in range(len(idx))])
        pp_src.extend(a.tolist())
        pp_dst.extend(b.tolist())
if len(pp_src) == 0:
    pp_intra = torch.empty((2,0), dtype=torch.long)
else:
    pp_intra = torch.tensor(np.vstack([pp_src, pp_dst]), dtype=torch.long)
data_full["planet", "in_system", "planet"].edge_index = pp_intra

# Aristas star <-> star por vecindad espacial (dentro de radio)
print("Construyendo aristas star-star (vecindad espacial)...")
neighbors = tree.query_radius(coords_rad, r=radius_rad, return_distance=False)
ss_src, ss_dst, ss_attr = [], [], []
for i, neigh in enumerate(neighbors):
    for j in neigh:
        if i == j:
            continue
        # distancia arcsec
        #sep_rad = BallTree.haversine_distances(coords_rad[i:i+1], coords_rad[j:j+1])[0,0]
        sep_rad = haversine_distances(coords_rad[i:i+1], coords_rad[j:j+1])[0,0]

        sep_arcsec = float(sep_rad * ARCSEC_PER_RAD)
        ss_src.append(i); ss_dst.append(j); ss_attr.append([sep_arcsec])
if len(ss_src) == 0:
    edge_ss = torch.empty((2,0), dtype=torch.long)
    edge_ss_attr = torch.empty((0,1), dtype=torch.float32)
else:
    edge_ss = torch.tensor(np.vstack([ss_src, ss_dst]), dtype=torch.long)
    edge_ss_attr = torch.tensor(np.array(ss_attr), dtype=torch.float32)

data_full["star", "nearby", "star"].edge_index = edge_ss
data_full["star", "nearby", "star"].edge_attr = edge_ss_attr

# Índices auxiliares: planetas por estrella y estrellas vecinas
planets_by_star: Dict[int, List[int]] = {}
for p_idx, s_idx in enumerate(star_indices):
    planets_by_star.setdefault(int(s_idx), []).append(int(p_idx))

star_neighbors = {i: set() for i in range(len(stars_df))}
for i, neigh in enumerate(neighbors):
    for j in neigh:
        if i != j:
            star_neighbors[i].add(int(j))

# Aristas planet-planet ephemeris-like entre estrellas diferentes
print("Construyendo aristas planet-planet (ephemeris-like) entre estrellas cercanas...")
epi_src, epi_dst, epi_attr = [], [], []
count_pairs = 0
for s in tqdm(range(len(stars_df)), total=len(stars_df)):
    pis = planets_by_star.get(s, [])
    if not pis:
        continue
    nstars = star_neighbors[s]
    for t in nstars:
        # Solo entre estrellas distintas
        pts = planets_by_star.get(t, [])
        if not pts:
            continue
        # Distancia angular estrella-estrella (la tenemos como atributo; opcional como edge attr promedio)
        #sep_rad = BallTree.haversine_distances(coords_rad[s:s+1], coords_rad[t:t+1])[0,0]
        sep_rad = haversine_distances(coords_rad[s:s+1], coords_rad[t:t+1])[0,0]
        theta_arcsec = float(sep_rad * ARCSEC_PER_RAD)
        if theta_arcsec > ANGULAR_RADIUS_ARCSEC_NEIGHBOR:
            continue
        # Compara KOIs de s vs t
        for i in pis:
            Pi = P_days[i]
            T0i = T0_days[i]
            if not np.isfinite(Pi) or Pi <= 0 or not np.isfinite(T0i):
                continue
            for j in pts:
                Pj = P_days[j]
                T0j = T0_days[j]
                if not np.isfinite(Pj) or Pj <= 0 or not np.isfinite(T0j):
                    continue
                # Filtro por periodo
                rel = abs(Pi - Pj) / max(min(Pi, Pj), 1e-6)
                if rel > EPHEMERIS_MAX_REL_PERIOD_DIFF:
                    continue
                # Filtro por época "plegada"
                dT_hours = folded_epoch_diff_hours(T0i, Pi, T0j, Pj)
                if dT_hours > EPHEMERIS_MAX_EPOCH_DIFF_HOURS:
                    continue
                # Atributos de arista: [rel_period_diff, dT_hours, theta_arcsec]
                attrs = [float(rel), float(dT_hours), float(theta_arcsec)]
                epi_src.append(i); epi_dst.append(j); epi_attr.append(attrs)
                # También agregamos la inversa
                epi_src.append(j); epi_dst.append(i); epi_attr.append(attrs)
                count_pairs += 1

if len(epi_src) == 0:
    edge_epi = torch.empty((2,0), dtype=torch.long)
    edge_epi_attr = torch.empty((0,3), dtype=torch.float32)
else:
    edge_epi = torch.tensor(np.vstack([epi_src, epi_dst]), dtype=torch.long)
    edge_epi_attr = torch.tensor(np.array(epi_attr), dtype=torch.float32)

data_full["planet", "ephemeris", "planet"].edge_index = edge_epi
data_full["planet", "ephemeris", "planet"].edge_attr = edge_epi_attr

# Etiquetas de planeta
data_full["planet"].y = torch.tensor(y_planet, dtype=torch.long)

# Limpia self-loops si los hubiera
for rel in data_full.edge_types:
    ei = data_full[rel].edge_index
    ea = data_full[rel].edge_attr if "edge_attr" in data_full[rel] else None
    ei2, mask = remove_self_loops(ei)
    data_full[rel].edge_index = ei2
    if ea is not None and mask is not None:
        data_full[rel].edge_attr = ea[mask]

print(data_full)
print("Resumen aristas:")
for rel in data_full.edge_types:
    print(f"  {rel}: {data_full[rel].edge_index.size(1)} edges, "
          f"edge_attr_dim={None if 'edge_attr' not in data_full[rel] else data_full[rel].edge_attr.size(1)}")

# =========================
# Split por grupos (kepid) y subgrafos
# =========================

# Grupos por kepid para planetas etiquetados (0/1)
labeled_mask = (y_planet == 0) | (y_planet == 1)
planets_kepid = planets_df["kepid"].astype(int).values
groups = planets_kepid[labeled_mask]

gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
train_idx_labeled, rest_idx_labeled = next(gss1.split(np.where(labeled_mask)[0], groups=groups))

# índices globales de planetas
labeled_indices = np.where(labeled_mask)[0]
train_planet_idx = labeled_indices[train_idx_labeled]
rest_planet_idx = labeled_indices[rest_idx_labeled]

# Ahora divide rest en val/test
groups_rest = planets_kepid[rest_planet_idx]
gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=SEED+1)
val_rel, test_rel = next(gss2.split(rest_planet_idx, groups=groups_rest))
val_planet_idx = rest_planet_idx[val_rel]
test_planet_idx = rest_planet_idx[test_rel]

def kepids_from_planet_indices(pidx: np.ndarray) -> set:
    return set(planets_kepid[pidx])

train_kepids = kepids_from_planet_indices(train_planet_idx)
val_kepids   = kepids_from_planet_indices(val_planet_idx)
test_kepids  = kepids_from_planet_indices(test_planet_idx)

# Máscaras de nodos (por tipo) para inducir subgrafos
def masks_for_split(split_kepids: set):
    # estrellas del split
    star_mask = np.array([int(k) in split_kepids for k in stars_df["kepid"].astype(int).values], dtype=bool)
    # planetas del split: incluye todos los KOIs (labeled y CANDIDATE) de esos kepid
    planet_mask = np.array([int(k) in split_kepids for k in planets_df["kepid"].astype(int).values], dtype=bool)
    # y dentro de ellos, quiénes están etiquetados
    planet_labeled_mask = planet_mask & labeled_mask
    return star_mask, planet_mask, planet_labeled_mask

train_star_mask, train_planet_mask, train_planet_labeled_mask = masks_for_split(train_kepids)
val_star_mask,   val_planet_mask,   val_planet_labeled_mask   = masks_for_split(val_kepids)
test_star_mask,  test_planet_mask,  test_planet_labeled_mask  = masks_for_split(test_kepids)

def induce_subgraph(data: HeteroData,
                    star_mask: np.ndarray,
                    planet_mask: np.ndarray) -> Tuple[HeteroData, Dict[str, np.ndarray]]:
    """
    Induce un subgrafo heterogéneo manteniendo índices relativos (se remapean).
    Devuelve data_sub y diccionario con arrays de mapeo { 'star': old2new, 'planet': old2new }
    """
    sub = HeteroData()

    # Remapeo de nodos
    star_old2new = -np.ones(data["star"].x.size(0), dtype=int)
    planet_old2new = -np.ones(data["planet"].x.size(0), dtype=int)

    star_new_idx = np.where(star_mask)[0]
    planet_new_idx = np.where(planet_mask)[0]

    star_old2new[star_new_idx] = np.arange(len(star_new_idx), dtype=int)
    planet_old2new[planet_new_idx] = np.arange(len(planet_new_idx), dtype=int)

    sub["star"].x = data["star"].x[star_new_idx]
    sub["planet"].x = data["planet"].x[planet_new_idx]
    sub["planet"].y = data["planet"].y[planet_new_idx]

    # Copiar aristas relevantes, remapeando índices y filtrando
    def remap_edges(rel):
        ei = data[rel].edge_index.numpy()
        src_type, _, dst_type = rel
        src_map = star_old2new if src_type == "star" else planet_old2new
        dst_map = star_old2new if dst_type == "star" else planet_old2new
        src_new = src_map[ei[0]]
        dst_new = dst_map[ei[1]]
        keep = (src_new >= 0) & (dst_new >= 0)
        if keep.sum() == 0:
            sub[rel].edge_index = torch.empty((2,0), dtype=torch.long)
            if "edge_attr" in data[rel]:
                sub[rel].edge_attr = torch.empty((0, data[rel].edge_attr.size(1)), dtype=torch.float32)
            return
        src_new = src_new[keep]
        dst_new = dst_new[keep]
        sub[rel].edge_index = torch.tensor(np.vstack([src_new, dst_new]), dtype=torch.long)
        if "edge_attr" in data[rel]:
            sub[rel].edge_attr = data[rel].edge_attr[torch.tensor(keep, dtype=torch.bool)]

    for rel in data.edge_types:
        remap_edges(rel)

    maps = {"star": star_old2new, "planet": planet_old2new}
    return sub, maps

print("Induciendo subgrafos (train/val/test) sin fuga de información...")
data_train, map_train = induce_subgraph(data_full, train_star_mask, train_planet_mask)
data_val,   map_val   = induce_subgraph(data_full, val_star_mask,   val_planet_mask)
data_test,  map_test  = induce_subgraph(data_full, test_star_mask,  test_planet_mask)

# Máscaras de entrenamiento dentro de cada subgrafo (solo planetas etiquetados)
train_labeled_in_sub = ((data_train["planet"].y == 0) | (data_train["planet"].y == 1))
val_labeled_in_sub   = ((data_val["planet"].y == 0)   | (data_val["planet"].y == 1))
test_labeled_in_sub  = ((data_test["planet"].y == 0)  | (data_test["planet"].y == 1))

# =========================
# Modelo heterogéneo
# =========================

class HeteroSAGETransformer(nn.Module):
    """
    - Transformaciones lineales por tipo de nodo -> HIDDEN_DIM
    - HeteroConv con:
        SAGEConv para: hosts, hosted_by, in_system
        TransformerConv (edge_dim) para: nearby (star-star), ephemeris (planet-planet)
    - Dos capas de mensaje + BN/Dropout
    - Cabeza de clasificación en nodos 'planet' (2 clases)
    """
    def __init__(self, in_dims: Dict[str, int], hidden_dim=64, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # Proyecciones de entrada por tipo de nodo
        self.lin_in = nn.ModuleDict({
            ntype: nn.Linear(in_dim, hidden_dim) for ntype, in_dim in in_dims.items()
        })

        # BatchNorm por tipo de nodo
        self.bn1 = nn.ModuleDict({ntype: nn.BatchNorm1d(hidden_dim) for ntype in in_dims})
        self.bn2 = nn.ModuleDict({ntype: nn.BatchNorm1d(hidden_dim) for ntype in in_dims})

        # Definición de convoluciones por relación
        # Capa 1
        self.conv1 = HeteroConv({
            ("star","hosts","planet"): SAGEConv((-1, -1), hidden_dim),
            ("planet","hosted_by","star"): SAGEConv((-1, -1), hidden_dim),
            ("planet","in_system","planet"): SAGEConv((-1, -1), hidden_dim),
            ("star","nearby","star"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=1, beta=True),
            ("planet","ephemeris","planet"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=3, beta=True),
        }, aggr="sum")

        # Capa 2
        self.conv2 = HeteroConv({
            ("star","hosts","planet"): SAGEConv((-1, -1), hidden_dim),
            ("planet","hosted_by","star"): SAGEConv((-1, -1), hidden_dim),
            ("planet","in_system","planet"): SAGEConv((-1, -1), hidden_dim),
            ("star","nearby","star"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=1, beta=True),
            ("planet","ephemeris","planet"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=3, beta=True),
        }, aggr="sum")

        # Cabeza de clasificación para planet
        self.head_planet = nn.Linear(hidden_dim, 2)

    def forward(self, x_dict, edge_index_dict, edge_attr_dict=None, return_embeddings=False):
        # Proyección inicial
        #h = {ntype: F.relu(self.lin_inntype) for ntype, x in x_dict.items()}
        h = {ntype: F.relu(self.lin_in[ntype](x)) for ntype, x in x_dict.items()}

        # Capa 1
        h1 = self.conv1(
            h, edge_index_dict,
            edge_attr_dict={
                ("star","nearby","star"): edge_attr_dict.get(("star","nearby","star")),
                ("planet","ephemeris","planet"): edge_attr_dict.get(("planet","ephemeris","planet")),
            } if edge_attr_dict is not None else None
        )
        for ntype in h1:
            h1[ntype] = self.bn1[ntype](h1[ntype])
            h1[ntype] = F.relu(h1[ntype])
            h1[ntype] = F.dropout(h1[ntype], p=self.dropout, training=self.training)

        # Capa 2
        h2 = self.conv2(
            h1, edge_index_dict,
            edge_attr_dict={
                ("star","nearby","star"): edge_attr_dict.get(("star","nearby","star")),
                ("planet","ephemeris","planet"): edge_attr_dict.get(("planet","ephemeris","planet")),
            } if edge_attr_dict is not None else None
        )
        for ntype in h2:
            h2[ntype] = self.bn2[ntype](h2[ntype])
            h2[ntype] = F.relu(h2[ntype])
            h2[ntype] = F.dropout(h2[ntype], p=self.dropout, training=self.training)
        # Logits en planet
        logits_planet = self.head_planet(h2["planet"])

        if return_embeddings:
            return logits_planet, h2  # h2 contiene embeddings por tipo; en particular h2["planet"]
        return logits_planet

# Inicializa modelo
in_dims = {
    "star": data_train["star"].x.size(1),
    "planet": data_train["planet"].x.size(1),
}
model = HeteroSAGETransformer(in_dims, hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(DEVICE)

# Pérdida con ponderación por clase (para desbalanceo)
y_train_np = data_train["planet"].y[train_labeled_in_sub].cpu().numpy()
num_pos = int((y_train_np == 1).sum())
num_neg = int((y_train_np == 0).sum())
pos_weight = num_neg / max(num_pos, 1)
class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# Mover tensores al dispositivo para cada split
def to_device(data: HeteroData, device):
    data = data.clone()
    data["star"].x = data["star"].x.to(device)
    data["planet"].x = data["planet"].x.to(device)
    data["planet"].y = data["planet"].y.to(device)
    for rel in data.edge_types:
        data[rel].edge_index = data[rel].edge_index.to(device)
        if "edge_attr" in data[rel]:
            data[rel].edge_attr = data[rel].edge_attr.to(device)
    return data

data_train = to_device(data_train, DEVICE)
data_val   = to_device(data_val, DEVICE)
data_test  = to_device(data_test, DEVICE)

def forward_pass(data: HeteroData, mask_labeled: torch.Tensor):
    logits = model(
        {"star": data["star"].x, "planet": data["planet"].x},
        {
            ("star","hosts","planet"): data["star","hosts","planet"].edge_index,
            ("planet","hosted_by","star"): data["planet","hosted_by","star"].edge_index,
            ("planet","in_system","planet"): data["planet","in_system","planet"].edge_index,
            ("star","nearby","star"): data["star","nearby","star"].edge_index,
            ("planet","ephemeris","planet"): data["planet","ephemeris","planet"].edge_index,
        },
        edge_attr_dict={
            ("star","nearby","star"): data["star","nearby","star"].edge_attr if "edge_attr" in data["star","nearby","star"] else None,
            ("planet","ephemeris","planet"): data["planet","ephemeris","planet"].edge_attr if "edge_attr" in data["planet","ephemeris","planet"] else None,
        }
    )
    y = data["planet"].y
    if mask_labeled.sum() == 0:
        return None, None, None
    loss = criterion(logits[mask_labeled], y[mask_labeled])
    preds = logits.argmax(dim=1)
    acc = (preds[mask_labeled] == y[mask_labeled]).float().mean().item()
    return loss, acc, preds

best_val_loss = np.inf
best_state = None
no_improve = 0

print("\nEntrenando...")
for epoch in range(1, EPOCHS+1):
    model.train()
    optimizer.zero_grad()
    loss_train, acc_train, _ = forward_pass(data_train, train_labeled_in_sub)
    if loss_train is None:
        raise RuntimeError("No hay nodos etiquetados en el subgrafo de entrenamiento.")
    loss_train.backward()
    optimizer.step()

    # Validación
    model.eval()
    with torch.no_grad():
        loss_val, acc_val, _ = forward_pass(data_val, val_labeled_in_sub)

    scheduler.step(loss_val.item())
    print(f"Época {epoch:03d} | TrainLoss={loss_train.item():.4f} Acc={acc_train:.4f} "
          f"| ValLoss={loss_val.item():.4f} Acc={acc_val:.4f}")

    if loss_val.item() + 1e-5 < best_val_loss:
        best_val_loss = loss_val.item()
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print("Early stopping por paciencia.")
            break

# Carga mejor estado
if best_state is not None:
    model.load_state_dict(best_state)
# ======================================================
# Exportar artefactos para PRODUCCIÓN (pesos + preproc + meta)
# ======================================================
from joblib import dump

# 1) Directorios
PREPROC_DIR = os.path.join(SAVE_DIR, "preproc")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PREPROC_DIR, exist_ok=True)

# 2) Guardar PESOS (formato checkpoint con metadatos básicos)
checkpoint = {
    "state_dict": best_state if best_state is not None else model.state_dict(),
    "in_dims": in_dims,            # {"star": int, "planet": int}
    "hidden_dim": HIDDEN_DIM,
    "dropout": DROPOUT,
}
torch.save(checkpoint, os.path.join(SAVE_DIR, "model_state.pt"))
print(f"[Export] Pesos guardados en: {os.path.join(SAVE_DIR, 'model_state.pt')}")

# 3) Guardar PREPROCESADORES (evita drift y leakage en producción)
dump(imp_star,   os.path.join(PREPROC_DIR, "imp_star.pkl"))
dump(scl_star,   os.path.join(PREPROC_DIR, "scl_star.pkl"))
dump(imp_planet, os.path.join(PREPROC_DIR, "imp_planet.pkl"))
dump(scl_planet, os.path.join(PREPROC_DIR, "scl_planet.pkl"))
print(f"[Export] Preprocesadores guardados en: {PREPROC_DIR}")

# 4) Guardar METADATOS útiles para inferencia
meta = {
    "csv_path_used_to_fit_preproc": CSV_PATH,
    "star_feat_cols": star_feat_cols,      # columnas efectivas usadas
    "planet_feat_cols": planet_feat_cols,  # columnas efectivas usadas
    "thresholds": {
        "ANGULAR_RADIUS_ARCSEC_NEIGHBOR": ANGULAR_RADIUS_ARCSEC_NEIGHBOR,
        "EPHEMERIS_MAX_REL_PERIOD_DIFF": EPHEMERIS_MAX_REL_PERIOD_DIFF,
        "EPHEMERIS_MAX_EPOCH_DIFF_HOURS": EPHEMERIS_MAX_EPOCH_DIFF_HOURS,
    },
    "training": {
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "patience": PATIENCE,
        "seed": SEED,
        "device": str(DEVICE),
    },
}
with open(os.path.join(SAVE_DIR, "meta_infer.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"[Export] Metadatos guardados en: {os.path.join(SAVE_DIR, 'meta_infer.json')}")



# =========================
# Evaluación en Test
# =========================

model.eval()
with torch.no_grad():
    _, _, preds_test = forward_pass(data_test, test_labeled_in_sub)

y_test = data_test["planet"].y[test_labeled_in_sub].detach().cpu().numpy()
y_pred = preds_test[test_labeled_in_sub].detach().cpu().numpy()

print("\nResultados en TEST")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["FALSE POSITIVE","CONFIRMED"]))
cm = confusion_matrix(y_test, y_pred)
print("Matriz de confusión:\n", cm)

# =========================
# Exportar embeddings de planeta
# =========================

def get_planet_embeddings(data: HeteroData) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits, hdict = model(
            {"star": data["star"].x, "planet": data["planet"].x},
            {
                ("star","hosts","planet"): data["star","hosts","planet"].edge_index,
                ("planet","hosted_by","star"): data["planet","hosted_by","star"].edge_index,
                ("planet","in_system","planet"): data["planet","in_system","planet"].edge_index,
                ("star","nearby","star"): data["star","nearby","star"].edge_index,
                ("planet","ephemeris","planet"): data["planet","ephemeris","planet"].edge_index,
            },
            edge_attr_dict={
                ("star","nearby","star"): data["star","nearby","star"].edge_attr if "edge_attr" in data["star","nearby","star"] else None,
                ("planet","ephemeris","planet"): data["planet","ephemeris","planet"].edge_attr if "edge_attr" in data["planet","ephemeris","planet"] else None,
            },
            return_embeddings=True
        )
    emb = hdict["planet"].detach().cpu().numpy()
    return emb

print("\nExtrayendo embeddings de planeta en cada split...")
emb_train = get_planet_embeddings(data_train)
emb_val   = get_planet_embeddings(data_val)
emb_test  = get_planet_embeddings(data_test)

# Guarda a CSV (alineado al subgrafo: orden de planetas en data_[split]["planet"].x)
pd.DataFrame(emb_train).to_csv(os.path.join(SAVE_DIR, "emb_planet_train.csv"), index=False)
pd.DataFrame(emb_val).to_csv(os.path.join(SAVE_DIR, "emb_planet_val.csv"), index=False)
pd.DataFrame(emb_test).to_csv(os.path.join(SAVE_DIR, "emb_planet_test.csv"), index=False)

print(f"Embeddings guardados en: {SAVE_DIR}")

# =========================
# (Opcional) Concatenar embeddings con features tabulares
# =========================
# NOTA: Para fusionar con tu MLP/XGBoost, mapea de vuelta los índices del subgrafo
# a los índices originales de planets_df usando 'map_train["planet"]' (old->new invertible donde != -1).
# Ejemplo:

def invert_map(old2new: np.ndarray) -> Dict[int, int]:
    inv = {}
    for old_idx, new_idx in enumerate(old2new):
        if new_idx >= 0:
            inv[int(new_idx)] = int(old_idx)
    return inv

inv_train = invert_map(map_train["planet"])
inv_val   = invert_map(map_val["planet"])
inv_test  = invert_map(map_test["planet"])

# Exporta índices originales por fila de embedding (para poder 'join' con tu dataframe)
pd.DataFrame({"planet_index_original": [inv_train[i] for i in range(len(emb_train))]}).to_csv(
    os.path.join(SAVE_DIR, "emb_train_index_map.csv"), index=False)
pd.DataFrame({"planet_index_original": [inv_val[i] for i in range(len(emb_val))]}).to_csv(
    os.path.join(SAVE_DIR, "emb_val_index_map.csv"), index=False)
pd.DataFrame({"planet_index_original": [inv_test[i] for i in range(len(emb_test))]}).to_csv(
    os.path.join(SAVE_DIR, "emb_test_index_map.csv"), index=False)

print("Índices originales guardados para facilitar la fusión con el dataset tabular.")