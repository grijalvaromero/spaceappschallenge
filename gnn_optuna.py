# -*- coding: utf-8 -*-
"""
GNN heterogénea para KOIs (Kepler) con Optuna para optimización de hiperparámetros.
 - Vecindad espacial (star-star)
 - Ephemeris-like (planet-planet entre estrellas cercanas y conjunción de período/época)
 - Semi-supervisado (CONFIRMED vs FALSE POSITIVE), CANDIDATE como unlabeled
 - Split por grupos (kepid) sin fuga de info (subgrafos por split)
 - Exporta embeddings de planeta para fusionar con modelo tabular

Autor: Ing. Luis (Modificado por Gemini para Optuna)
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
from sklearn.neighbors import BallTree
from sklearn.metrics.pairwise import haversine_distances

# PyTorch Geometric
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, TransformerConv
from torch_geometric.utils import remove_self_loops

# Optuna
import optuna

# =========================
# Configuración general y constantes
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


CSV_PATH = "./data/con_nulos.csv"
SAVE_DIR = "./outputs_gnn_optuna"
os.makedirs(SAVE_DIR, exist_ok=True)

# Umbrales para aristas (CONSTANTES, no se optimizan)
ANGULAR_RADIUS_ARCSEC_NEIGHBOR = 120.0
EPHEMERIS_MAX_REL_PERIOD_DIFF = 0.005
EPHEMERIS_MAX_EPOCH_DIFF_HOURS = 3.0

# Parámetros para Optuna (RANGOS Y VALORES DEFICTOS, los anteriores eran CONSTANTES)
OPTUNA_EPOCHS = 80 # Se reduce para que cada trial sea más rápido
OPTUNA_PATIENCE = 10 # Paciencia más corta para ensayos rápidos
OPTUNA_N_TRIALS = 50 # Número de ensayos a ejecutar

# =========================
# Utilidades matemáticas
# =========================

ARCSEC_PER_RAD = 206264.806
DEG2RAD = math.pi / 180.0
BKJD_TO_BJD_OFFSET = 2454833.0

# Se asume que 'utils.py' tiene estas funciones
from utils import angular_separation_arcsec, folded_epoch_diff_hours

# =========================
# Funciones de Preparación (MOVIMOS EL CÓDIGO DE CARGA AQUÍ)
# =========================

print(f"Usando dispositivo: {DEVICE}")

def load_and_prepare_data():
    """Carga, imputa, escala y construye el grafo completo."""
    df = pd.read_csv(CSV_PATH)
    df=df.drop(['koi_pdisposition','koi_score','koi_fpflag_ss','koi_fpflag_co'],axis=1)

    # Determina columnas presentes de interés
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

    # Prepara estrellas (únicas por kepid)
    stars_df = df.drop_duplicates("kepid").reset_index(drop=True)
    stars_df = stars_df[["kepid"] + star_feat_cols]

    # Prepara planetas/KOIs: todas las filas
    planets_df = df.copy()

    # Etiquetas (binarias)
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
        T0_bjd = T0_bjd.fillna(T0_bkjd + BKJD_TO_BJD_OFFSET)

    planets_df["T0_BJD"] = T0_bjd

    # Mapa de kepid -> índice de estrella
    kepid2star = {int(k): i for i, k in enumerate(stars_df["kepid"].astype(int).values)}
    host_star_index = planets_df["kepid"].astype(int).map(kepid2star).values

    # Imputación y escalado
    imp_star = SimpleImputer(strategy="median")
    scl_star = StandardScaler()
    X_star = imp_star.fit_transform(stars_df[star_feat_cols].astype(float))
    X_star = scl_star.fit_transform(X_star)

    imp_planet = SimpleImputer(strategy="median")
    scl_planet = StandardScaler()
    X_planet = imp_planet.fit_transform(planets_df[planet_feat_cols].astype(float))
    X_planet = scl_planet.fit_transform(X_planet)

    P_days = planets_df["koi_period"].astype(float).values if "koi_period" in planets_df.columns else np.full(len(planets_df), np.nan)
    T0_days = planets_df["T0_BJD"].astype(float).values

    # Coordenadas estelares para BallTree
    stars_ra_deg = stars_df["ra"].astype(float).values
    stars_dec_deg = stars_df["dec"].astype(float).values
    coords_rad = np.column_stack((np.deg2rad(stars_dec_deg), np.deg2rad(stars_ra_deg)))
    tree = BallTree(coords_rad, metric='haversine')
    radius_rad = (ANGULAR_RADIUS_ARCSEC_NEIGHBOR / ARCSEC_PER_RAD)

    # Construcción del grafo base (data_full)
    data_full = HeteroData()
    data_full["star"].x = torch.tensor(X_star, dtype=torch.float32)
    data_full["planet"].x = torch.tensor(X_planet, dtype=torch.float32)

    # Aristas star <-> planet
    star_indices = host_star_index.astype(int)
    planet_indices = np.arange(len(planets_df), dtype=int)
    edge_sp = torch.tensor(np.vstack([star_indices, planet_indices]), dtype=torch.long)
    edge_ps = torch.tensor(np.vstack([planet_indices, star_indices]), dtype=torch.long)
    data_full["star", "hosts", "planet"].edge_index = edge_sp
    data_full["planet", "hosted_by", "star"].edge_index = edge_ps

    # Aristas planet <-> planet intra-KEPID
    pp_src, pp_dst = [], []
    for k, grp in planets_df.groupby("kepid").groups.items():
        idx = np.array(list(grp), dtype=int)
        if len(idx) > 1:
            a = np.repeat(idx, len(idx)-1)
            b = np.concatenate([np.delete(idx, i) for i in range(len(idx))])
            pp_src.extend(a.tolist())
            pp_dst.extend(b.tolist())
    pp_intra = torch.tensor(np.vstack([pp_src, pp_dst]), dtype=torch.long) if pp_src else torch.empty((2,0), dtype=torch.long)
    data_full["planet", "in_system", "planet"].edge_index = pp_intra

    # Aristas star <-> star por vecindad espacial
    print("Construyendo aristas star-star (vecindad espacial)...")
    neighbors = tree.query_radius(coords_rad, r=radius_rad, return_distance=False)
    ss_src, ss_dst, ss_attr = [], [], []
    for i, neigh in enumerate(neighbors):
        for j in neigh:
            if i == j:
                continue
            sep_rad = haversine_distances(coords_rad[i:i+1], coords_rad[j:j+1])[0,0]
            sep_arcsec = float(sep_rad * ARCSEC_PER_RAD)
            ss_src.append(i); ss_dst.append(j); ss_attr.append([sep_arcsec])

    edge_ss = torch.tensor(np.vstack([ss_src, ss_dst]), dtype=torch.long) if ss_src else torch.empty((2,0), dtype=torch.long)
    edge_ss_attr = torch.tensor(np.array(ss_attr), dtype=torch.float32) if ss_attr else torch.empty((0,1), dtype=torch.float32)
    data_full["star", "nearby", "star"].edge_index = edge_ss
    data_full["star", "nearby", "star"].edge_attr = edge_ss_attr

    # Aristas planet-planet ephemeris-like
    print("Construyendo aristas planet-planet (ephemeris-like) entre estrellas cercanas...")
    planets_by_star: Dict[int, List[int]] = {}
    for p_idx, s_idx in enumerate(star_indices):
        planets_by_star.setdefault(int(s_idx), []).append(int(p_idx))

    star_neighbors = {i: set() for i in range(len(stars_df))}
    for i, neigh in enumerate(neighbors):
        for j in neigh:
            if i != j:
                star_neighbors[i].add(int(j))

    epi_src, epi_dst, epi_attr = [], [], []
    for s in tqdm(range(len(stars_df)), total=len(stars_df), desc="Ephemeris edges"):
        pis = planets_by_star.get(s, [])
        if not pis: continue
        nstars = star_neighbors[s]
        for t in nstars:
            pts = planets_by_star.get(t, [])
            if not pts: continue
            sep_rad = haversine_distances(coords_rad[s:s+1], coords_rad[t:t+1])[0,0]
            theta_arcsec = float(sep_rad * ARCSEC_PER_RAD)
            if theta_arcsec > ANGULAR_RADIUS_ARCSEC_NEIGHBOR: continue
            for i in pis:
                Pi, T0i = P_days[i], T0_days[i]
                if not np.isfinite(Pi) or Pi <= 0 or not np.isfinite(T0i): continue
                for j in pts:
                    Pj, T0j = P_days[j], T0_days[j]
                    if not np.isfinite(Pj) or Pj <= 0 or not np.isfinite(T0j): continue
                    rel = abs(Pi - Pj) / max(min(Pi, Pj), 1e-6)
                    if rel > EPHEMERIS_MAX_REL_PERIOD_DIFF: continue
                    dT_hours = folded_epoch_diff_hours(T0i, Pi, T0j, Pj)
                    if dT_hours > EPHEMERIS_MAX_EPOCH_DIFF_HOURS: continue
                    attrs = [float(rel), float(dT_hours), float(theta_arcsec)]
                    epi_src.append(i); epi_dst.append(j); epi_attr.append(attrs)
                    epi_src.append(j); epi_dst.append(i); epi_attr.append(attrs)

    edge_epi = torch.tensor(np.vstack([epi_src, epi_dst]), dtype=torch.long) if epi_src else torch.empty((2,0), dtype=torch.long)
    edge_epi_attr = torch.tensor(np.array(epi_attr), dtype=torch.float32) if epi_attr else torch.empty((0,3), dtype=torch.float32)

    data_full["planet", "ephemeris", "planet"].edge_index = edge_epi
    data_full["planet", "ephemeris", "planet"].edge_attr = edge_epi_attr

    # Etiquetas de planeta
    data_full["planet"].y = torch.tensor(y_planet, dtype=torch.long)

    # Limpia self-loops
    for rel in data_full.edge_types:
        ei = data_full[rel].edge_index
        ea = data_full[rel].edge_attr if "edge_attr" in data_full[rel] else None
        ei2, mask = remove_self_loops(ei)
        data_full[rel].edge_index = ei2
        if ea is not None and mask is not None:
            data_full[rel].edge_attr = ea[mask]

    return data_full, planets_df, stars_df, planet_indices, star_indices, y_planet



def kepids_from_planet_indices(pidx: np.ndarray, planets_df: pd.DataFrame) -> set:
    planets_kepid = planets_df["kepid"].astype(int).values
    return set(planets_kepid[pidx])

def masks_for_split(split_kepids: set, planets_df: pd.DataFrame, stars_df: pd.DataFrame, labeled_mask: np.ndarray):
    # estrellas del split
    star_mask = np.array([int(k) in split_kepids for k in stars_df["kepid"].astype(int).values], dtype=bool)
    # planetas del split
    planet_mask = np.array([int(k) in split_kepids for k in planets_df["kepid"].astype(int).values], dtype=bool)
    # planetas etiquetados en el split
    planet_labeled_mask = planet_mask & labeled_mask
    return star_mask, planet_mask, planet_labeled_mask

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
            # El uso de torch.tensor(keep, dtype=torch.bool) está correcto para el indexado
            sub[rel].edge_attr = data[rel].edge_attr[torch.tensor(keep, dtype=torch.bool)]

    for rel in data.edge_types:
        remap_edges(rel)

    maps = {"star": star_old2new, "planet": planet_old2new}
    return sub, maps

def get_data_splits(data_full: HeteroData, planets_df: pd.DataFrame, stars_df: pd.DataFrame, y_planet: np.ndarray):
    """Realiza el split por grupos y induce los subgrafos de Train, Val y Test."""
    labeled_mask = (y_planet == 0) | (y_planet == 1)
    planets_kepid = planets_df["kepid"].astype(int).values
    groups = planets_kepid[labeled_mask]

    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
    train_idx_labeled, rest_idx_labeled = next(gss1.split(np.where(labeled_mask)[0], groups=groups))

    labeled_indices = np.where(labeled_mask)[0]
    train_planet_idx = labeled_indices[train_idx_labeled]
    rest_planet_idx = labeled_indices[rest_idx_labeled]

    groups_rest = planets_kepid[rest_planet_idx]
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=SEED+1)
    val_rel, test_rel = next(gss2.split(rest_planet_idx, groups=groups_rest))
    val_planet_idx = rest_planet_idx[val_rel]
    test_planet_idx = rest_planet_idx[test_rel]

    train_kepids = kepids_from_planet_indices(train_planet_idx, planets_df)
    val_kepids   = kepids_from_planet_indices(val_planet_idx, planets_df)
    test_kepids  = kepids_from_planet_indices(test_planet_idx, planets_df)

    train_star_mask, train_planet_mask, train_planet_labeled_mask = masks_for_split(train_kepids, planets_df, stars_df, labeled_mask)
    val_star_mask,   val_planet_mask,   val_planet_labeled_mask   = masks_for_split(val_kepids, planets_df, stars_df, labeled_mask)
    test_star_mask,  test_planet_mask,  test_planet_labeled_mask  = masks_for_split(test_kepids, planets_df, stars_df, labeled_mask)

    print("Induciendo subgrafos (train/val/test) sin fuga de información...")
    data_train, map_train = induce_subgraph(data_full, train_star_mask, train_planet_mask)
    data_val,   map_val   = induce_subgraph(data_full, val_star_mask,   val_planet_mask)
    data_test,  map_test  = induce_subgraph(data_full, test_star_mask,  test_planet_mask)

    # Máscaras de entrenamiento dentro de cada subgrafo (solo planetas etiquetados)
    train_labeled_in_sub = ((data_train["planet"].y == 0) | (data_train["planet"].y == 1))
    val_labeled_in_sub   = ((data_val["planet"].y == 0)   | (data_val["planet"].y == 1))
    test_labeled_in_sub  = ((data_test["planet"].y == 0)  | (data_test["planet"].y == 1))

    return (data_train, train_labeled_in_sub), (data_val, val_labeled_in_sub), (data_test, test_labeled_in_sub), (map_train, map_val, map_test)


# =========================
# Modelo heterogéneo (COPIADA DEL CÓDIGO ORIGINAL)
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
            return logits_planet, h2
        return logits_planet


# Función para mover a dispositivo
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

# =========================
# Función de entrenamiento (MODIFICADA PARA RETORNAR EMBEDDINGS)
# =========================

def train_and_evaluate(model, data_train, train_labeled_in_sub, data_val, val_labeled_in_sub, criterion, optimizer, scheduler, epochs, patience, trial: Optional[optuna.Trial] = None):
    """
    Ejecuta el ciclo de entrenamiento y validación.
    Retorna la mejor pérdida de validación.
    """
    data_train = to_device(data_train, DEVICE)
    data_val = to_device(data_val, DEVICE)

    def forward_pass(data: HeteroData, mask_labeled: torch.Tensor):
        # Mapeo de argumentos para el forward de HeteroSAGETransformer
        x_dict = {"star": data["star"].x, "planet": data["planet"].x}
        edge_index_dict = {rel: data[rel].edge_index for rel in data.edge_types}
        edge_attr_dict = {rel: data[rel].edge_attr for rel in data.edge_types if "edge_attr" in data[rel]}

        logits = model(x_dict, edge_index_dict, edge_attr_dict)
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
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss_train, acc_train, _ = forward_pass(data_train, train_labeled_in_sub)
        loss_train.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            loss_val, acc_val, _ = forward_pass(data_val, val_labeled_in_sub)

        scheduler.step(loss_val.item())

        if loss_val.item() + 1e-5 < best_val_loss:
            best_val_loss = loss_val.item()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            best_epoch = epoch
        else:
            no_improve += 1
            if no_improve >= patience:
                break

        # Reportar para poda de Optuna
        if trial:
            trial.report(loss_val.item(), epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"Trial finalizado en época {epoch}. Mejor pérdida de validación: {best_val_loss:.4f} en época {best_epoch}.")
    return best_val_loss

# =========================
# Función Objetivo de Optuna
# =========================

# Carga y prepara los datos UNA SOLA VEZ fuera del bucle de Optuna
data_full, planets_df, stars_df, planet_indices, star_indices, y_planet = load_and_prepare_data()
(data_train, train_labeled_in_sub), (data_val, val_labeled_in_sub), (data_test, test_labeled_in_sub), maps = \
    get_data_splits(data_full, planets_df, stars_df, y_planet)

def objective(trial: optuna.Trial) -> float:
    # 1. Definición de Hiperparámetros Dinámicos
    # Dimensión oculta: {16, 32, 64, 128}
    hidden_dim = trial.suggest_categorical("hidden_dim", [16, 32, 64, 128])
    # Tasa de dropout: [0.1, 0.5]
    dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.1)
    # Tasa de aprendizaje: [1e-4, 1e-2] (logarítmico)
    lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)
    # Weight decay: [1e-6, 1e-4] (logarítmico)
    weight_decay = trial.suggest_loguniform("weight_decay", 1e-6, 1e-4)

    print(f"\n--- TRIAL {trial.number} ---")
    print(f"Hidden Dim: {hidden_dim}, Dropout: {dropout}, LR: {lr:.6f}, WD: {weight_decay:.6f}")

    # 2. Inicialización del Modelo y Componentes
    in_dims = {
        "star": data_train["star"].x.size(1),
        "planet": data_train["planet"].x.size(1),
    }
    model = HeteroSAGETransformer(in_dims, hidden_dim=hidden_dim, dropout=dropout).to(DEVICE)

    # Pérdida con ponderación por clase
    y_train_np = data_train["planet"].y[train_labeled_in_sub].cpu().numpy()
    num_pos = int((y_train_np == 1).sum())
    num_neg = int((y_train_np == 0).sum())
    pos_weight = num_neg / max(num_pos, 1)
    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 3. Entrenamiento y Evaluación
    val_loss = train_and_evaluate(
        model, data_train, train_labeled_in_sub, data_val, val_labeled_in_sub,
        criterion, optimizer, scheduler,
        epochs=OPTUNA_EPOCHS, patience=OPTUNA_PATIENCE, trial=trial
    )

    # 4. Retornar métrica objetivo (minimizar la pérdida de validación)
    return val_loss

# =========================
# Ejecución de Optuna
# =========================

if __name__ == '__main__':
    # Crear un estudio de Optuna
    # direction='minimize' porque queremos minimizar la pérdida de validación
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED), pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    # Ejecutar la optimización
    print(f"\nIniciando Optuna con {OPTUNA_N_TRIALS} trials...")
    study.optimize(objective, n_trials=OPTUNA_N_TRIALS, show_progress_bar=True)

    print("\n\n===========================================")
    print("        OPTIMIZACIÓN FINALIZADA            ")
    print("===========================================")
    print(f"Mejor pérdida de validación: {study.best_value:.4f}")
    print("Mejores Hiperparámetros:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print("===========================================")

    # Opcional: Reentrenar con los mejores hiperparámetros y evaluar en TEST
    best_params = study.best_params
    best_hidden_dim = best_params.get('hidden_dim', 32)
    best_dropout = best_params.get('dropout', 0.3)
    best_lr = best_params.get('lr', 1e-3)
    best_weight_decay = best_params.get('weight_decay', 1e-5)

    print("\nReentrenando el modelo final con los mejores parámetros...")

    # Inicialización del modelo final
    in_dims = {
        "star": data_train["star"].x.size(1),
        "planet": data_train["planet"].x.size(1),
    }
    model_final = HeteroSAGETransformer(in_dims, hidden_dim=best_hidden_dim, dropout=best_dropout).to(DEVICE)

    # Pérdida y optimizador final
    y_train_np = data_train["planet"].y[train_labeled_in_sub].cpu().numpy()
    num_pos = int((y_train_np == 1).sum())
    num_neg = int((y_train_np == 0).sum())
    pos_weight = num_neg / max(num_pos, 1)
    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=DEVICE)
    criterion_final = nn.CrossEntropyLoss(weight=class_weights)
    optimizer_final = torch.optim.Adam(model_final.parameters(), lr=best_lr, weight_decay=best_weight_decay)
    scheduler_final = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_final, mode='min', factor=0.5, patience=10) # Mayor paciencia para el final

    # Entrenamiento final
    train_and_evaluate(
        model_final, data_train, train_labeled_in_sub, data_val, val_labeled_in_sub,
        criterion_final, optimizer_final, scheduler_final,
        epochs=OPTUNA_EPOCHS * 2, patience=20 # Más épocas y paciencia para el modelo final
    )

    # Evaluación en Test
    model_final.eval()
    data_test_device = to_device(data_test, DEVICE) # Asegurar que test data esté en el dispositivo
    with torch.no_grad():
        # Uso de la función forward_pass definida implícitamente en el scope de train_and_evaluate
        # Redefinimos localmente para la evaluación en test
        def final_forward_pass(data: HeteroData):
            x_dict = {"star": data["star"].x, "planet": data["planet"].x}
            edge_index_dict = {rel: data[rel].edge_index for rel in data.edge_types}
            edge_attr_dict = {rel: data[rel].edge_attr for rel in data.edge_types if "edge_attr" in data[rel]}
            logits = model_final(x_dict, edge_index_dict, edge_attr_dict)
            return logits

        logits_test = final_forward_pass(data_test_device)
        preds_test = logits_test.argmax(dim=1)

    y_test = data_test_device["planet"].y[test_labeled_in_sub].detach().cpu().numpy()
    y_pred = preds_test[test_labeled_in_sub].detach().cpu().numpy()

    print("\nResultados en TEST con el modelo optimizado")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["FALSE POSITIVE","CONFIRMED"]))
    cm = confusion_matrix(y_test, y_pred)
    print("Matriz de confusión:\n", cm)