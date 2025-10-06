# -*- coding: utf-8 -*-
"""
Heterogeneous GNN for KOIs (Kepler) with:
 - Spatial neighborhood (star-star)
 - Ephemeris-like (planet-planet between nearby stars and period/epoch conjunction)
 - Semi-supervised (CONFIRMED vs FALSE POSITIVE), CANDIDATE as unlabeled
 - Split by groups (kepid) without information leakage (subgraphs per split)
 - Exports planet embeddings to merge with tabular model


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
from sklearn.neighbors import BallTree  #for  (haversine)
from sklearn.metrics.pairwise import haversine_distances

# PyTorch Geometric
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, TransformerConv
from torch_geometric.utils import remove_self_loops

# =========================
# General configuration
# =========================

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Device used: MAC MPS")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("Device used: GPU with CUDA")
else:
    DEVICE = torch.device("cpu")
    print("Device used: CPU")


CSV_PATH = "./data/con_nulos.csv"   # path to your CSV
SAVE_DIR = "./outputs_gnn"
os.makedirs(SAVE_DIR, exist_ok=True)

# Thresholds for edges
ANGULAR_RADIUS_ARCSEC_NEIGHBOR = 120.0   # Spatial neighborhood star-star and ephemeris filter [arcsec]
EPHEMERIS_MAX_REL_PERIOD_DIFF = 0.005    # |Pi - Pj| / min(Pi, Pj) <= 0.5%
EPHEMERIS_MAX_EPOCH_DIFF_HOURS = 3.0     # ΔT0 (folded) <= 3 hours

# Architecture / training
HIDDEN_DIM = 32
DROPOUT = 0.3
EPOCHS = 120
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 15

# =========================
# Mathematical utilities
# =========================

ARCSEC_PER_RAD = 206264.806
DEG2RAD = math.pi / 180.0
BKJD_TO_BJD_OFFSET = 2454833.0



from utils import angular_separation_arcsec, folded_epoch_diff_hours

# =========================
# Loading and preparation
# =========================

print(f"Using device: {DEVICE}")

df = pd.read_csv(CSV_PATH)
df=df.drop(['koi_pdisposition','koi_score','koi_fpflag_ss','koi_fpflag_co'],axis=1)

# Determine present columns of interest (some may be missing depending on CSV version)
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

# Keep rows with kepid and valid disposition
assert "kepid" in df.columns, "Column 'kepid' is required."
assert "koi_disposition" in df.columns, "Column 'koi_disposition' is required."
assert "ra" in df.columns and "dec" in df.columns, "'ra' and 'dec' are required."

# Prepare stars (unique by kepid)
stars_df = df.drop_duplicates("kepid").reset_index(drop=True)
stars_df = stars_df[["kepid"] + star_feat_cols]

# Prepare planets/KOIs: all rows
planets_df = df.copy()

# Binary labels on planet nodes: CONFIRMED=1, FALSE POSITIVE=0, CANDIDATE=-1 (unlabeled)
label_map = {"CONFIRMED": 1, "FALSE POSITIVE": 0}
labels_raw = planets_df["koi_disposition"].astype(str).str.strip()
y_planet = labels_raw.map(label_map).fillna(-1).astype(int).values

# Unified T0 in BJD
if "koi_time0" in planets_df.columns:
        T0_bjd = planets_df["koi_time0"].astype(float)
else:
        T0_bjd = pd.Series([np.nan]*len(planets_df))

if "koi_time0bk" in planets_df.columns:
        T0_bkjd = planets_df["koi_time0bk"].astype(float)
        # If koi_time0 is missing, use koi_time0bk + offset; if both exist and one is NaN, use the other.
        T0_bjd = T0_bjd.fillna(T0_bkjd + BKJD_TO_BJD_OFFSET)



planets_df["T0_BJD"] = T0_bjd

# Map kepid -> star index
kepid2star = {int(k): i for i, k in enumerate(stars_df["kepid"].astype(int).values)}
host_star_index = planets_df["kepid"].astype(int).map(kepid2star).values

# =========================
# Imputation and scaling
# =========================

# Stars
imp_star = SimpleImputer(strategy="median")
scl_star = StandardScaler()
X_star = imp_star.fit_transform(stars_df[star_feat_cols].astype(float))
X_star = scl_star.fit_transform(X_star)

# Planets
imp_planet = SimpleImputer(strategy="median")
scl_planet = StandardScaler()
X_planet = imp_planet.fit_transform(planets_df[planet_feat_cols].astype(float))
X_planet = scl_planet.fit_transform(X_planet)

# Periods (days) and T0 (BJD) as auxiliary arrays
P_days = planets_df["koi_period"].astype(float).values if "koi_period" in planets_df.columns else np.full(len(planets_df), np.nan)
T0_days = planets_df["T0_BJD"].astype(float).values

# Stellar coordinates in radians for BallTree (lat=dec, lon=ra)
stars_ra_deg = stars_df["ra"].astype(float).values
stars_dec_deg = stars_df["dec"].astype(float).values
coords_rad = np.column_stack((np.deg2rad(stars_dec_deg), np.deg2rad(stars_ra_deg)))
tree = BallTree(coords_rad, metric='haversine')

radius_rad = (ANGULAR_RADIUS_ARCSEC_NEIGHBOR / ARCSEC_PER_RAD)

# =========================
# Graph construction
# =========================

data_full = HeteroData()

# Nodes
data_full["star"].x = torch.tensor(X_star, dtype=torch.float32)
data_full["planet"].x = torch.tensor(X_planet, dtype=torch.float32)

# Edges star -> planet (host) and planet -> star (reverse)
star_indices = host_star_index.astype(int)
planet_indices = np.arange(len(planets_df), dtype=int)
edge_sp = torch.tensor(np.vstack([star_indices, planet_indices]), dtype=torch.long)
edge_ps = torch.tensor(np.vstack([planet_indices, star_indices]), dtype=torch.long)
data_full["star", "hosts", "planet"].edge_index = edge_sp
data_full["planet", "hosted_by", "star"].edge_index = edge_ps

# Edges planet <-> planet intra-KEPID (complete, bidirectional)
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

# Edges star <-> star by spatial neighborhood (within radius)
print("Building star-star edges (spatial neighborhood)...")
neighbors = tree.query_radius(coords_rad, r=radius_rad, return_distance=False)
ss_src, ss_dst, ss_attr = [], [], []
for i, neigh in enumerate(neighbors):
        for j in neigh:
                if i == j:
                        continue
                # arcsec distance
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

# Auxiliary indices: planets per star and neighboring stars
planets_by_star: Dict[int, List[int]] = {}
for p_idx, s_idx in enumerate(star_indices):
        planets_by_star.setdefault(int(s_idx), []).append(int(p_idx))

star_neighbors = {i: set() for i in range(len(stars_df))}
for i, neigh in enumerate(neighbors):
        for j in neigh:
                if i != j:
                        star_neighbors[i].add(int(j))

# Edges planet-planet ephemeris-like between different stars
print("Building planet-planet edges (ephemeris-like) between nearby stars...")
epi_src, epi_dst, epi_attr = [], [], []
count_pairs = 0
for s in tqdm(range(len(stars_df)), total=len(stars_df)):
        pis = planets_by_star.get(s, [])
        if not pis:
                continue
        nstars = star_neighbors[s]
        for t in nstars:
                # Only between different stars
                pts = planets_by_star.get(t, [])
                if not pts:
                        continue
                # Angular distance star-star (available as attribute; optionally as average edge attr)
                #sep_rad = BallTree.haversine_distances(coords_rad[s:s+1], coords_rad[t:t+1])[0,0]
                sep_rad = haversine_distances(coords_rad[s:s+1], coords_rad[t:t+1])[0,0]
                theta_arcsec = float(sep_rad * ARCSEC_PER_RAD)
                if theta_arcsec > ANGULAR_RADIUS_ARCSEC_NEIGHBOR:
                        continue
                # Compare KOIs of s vs t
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
                                # Filter by period
                                rel = abs(Pi - Pj) / max(min(Pi, Pj), 1e-6)
                                if rel > EPHEMERIS_MAX_REL_PERIOD_DIFF:
                                        continue
                                # Filter by folded epoch
                                dT_hours = folded_epoch_diff_hours(T0i, Pi, T0j, Pj)
                                if dT_hours > EPHEMERIS_MAX_EPOCH_DIFF_HOURS:
                                        continue
                                # Edge attributes: [rel_period_diff, dT_hours, theta_arcsec]
                                attrs = [float(rel), float(dT_hours), float(theta_arcsec)]
                                epi_src.append(i); epi_dst.append(j); epi_attr.append(attrs)
                                # Also add the inverse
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

# Planet labels
data_full["planet"].y = torch.tensor(y_planet, dtype=torch.long)

# Remove self-loops if any
for rel in data_full.edge_types:
        ei = data_full[rel].edge_index
        ea = data_full[rel].edge_attr if "edge_attr" in data_full[rel] else None
        ei2, mask = remove_self_loops(ei)
        data_full[rel].edge_index = ei2
        if ea is not None and mask is not None:
                data_full[rel].edge_attr = ea[mask]

print(data_full)
print("Edge summary:")
for rel in data_full.edge_types:
        print(f"  {rel}: {data_full[rel].edge_index.size(1)} edges, "
                    f"edge_attr_dim={None if 'edge_attr' not in data_full[rel] else data_full[rel].edge_attr.size(1)}")

# =========================
# Split by groups (kepid) and subgraphs
# =========================

# Groups by kepid for labeled planets (0/1)
labeled_mask = (y_planet == 0) | (y_planet == 1)
planets_kepid = planets_df["kepid"].astype(int).values
groups = planets_kepid[labeled_mask]

gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
train_idx_labeled, rest_idx_labeled = next(gss1.split(np.where(labeled_mask)[0], groups=groups))

# global indices of planets
labeled_indices = np.where(labeled_mask)[0]
train_planet_idx = labeled_indices[train_idx_labeled]
rest_planet_idx = labeled_indices[rest_idx_labeled]

# Now split rest into val/test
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

# Node masks (by type) to induce subgraphs
def masks_for_split(split_kepids: set):
        # stars in the split
        star_mask = np.array([int(k) in split_kepids for k in stars_df["kepid"].astype(int).values], dtype=bool)
        # planets in the split: includes all KOIs (labeled and CANDIDATE) of those kepid
        planet_mask = np.array([int(k) in split_kepids for k in planets_df["kepid"].astype(int).values], dtype=bool)
        # and within them, which are labeled
        planet_labeled_mask = planet_mask & labeled_mask
        return star_mask, planet_mask, planet_labeled_mask

train_star_mask, train_planet_mask, train_planet_labeled_mask = masks_for_split(train_kepids)
val_star_mask,   val_planet_mask,   val_planet_labeled_mask   = masks_for_split(val_kepids)
test_star_mask,  test_planet_mask,  test_planet_labeled_mask  = masks_for_split(test_kepids)

def induce_subgraph(data: HeteroData,
                                        star_mask: np.ndarray,
                                        planet_mask: np.ndarray) -> Tuple[HeteroData, Dict[str, np.ndarray]]:
        """
        Induce a heterogeneous subgraph maintaining relative indices (remapped).
        Returns data_sub and a dictionary with mapping arrays { 'star': old2new, 'planet': old2new }
        """
        sub = HeteroData()

        # Node remapping
        star_old2new = -np.ones(data["star"].x.size(0), dtype=int)
        planet_old2new = -np.ones(data["planet"].x.size(0), dtype=int)

        star_new_idx = np.where(star_mask)[0]
        planet_new_idx = np.where(planet_mask)[0]

        star_old2new[star_new_idx] = np.arange(len(star_new_idx), dtype=int)
        planet_old2new[planet_new_idx] = np.arange(len(planet_new_idx), dtype=int)

        sub["star"].x = data["star"].x[star_new_idx]
        sub["planet"].x = data["planet"].x[planet_new_idx]
        sub["planet"].y = data["planet"].y[planet_new_idx]

        # Copy relevant edges, remapping indices and filtering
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

print("Inducing subgraphs (train/val/test) without information leakage...")
data_train, map_train = induce_subgraph(data_full, train_star_mask, train_planet_mask)
data_val,   map_val   = induce_subgraph(data_full, val_star_mask,   val_planet_mask)
data_test,  map_test  = induce_subgraph(data_full, test_star_mask,  test_planet_mask)

# Training masks within each subgraph (only labeled planets)
train_labeled_in_sub = ((data_train["planet"].y == 0) | (data_train["planet"].y == 1))
val_labeled_in_sub   = ((data_val["planet"].y == 0)   | (data_val["planet"].y == 1))
test_labeled_in_sub  = ((data_test["planet"].y == 0)  | (data_test["planet"].y == 1))

# =========================
# Heterogeneous model
# =========================

class HeteroSAGETransformer(nn.Module):
        """
        - Linear transformations per node type -> HIDDEN_DIM
        - HeteroConv with:
                SAGEConv for: hosts, hosted_by, in_system
                TransformerConv (edge_dim) for: nearby (star-star), ephemeris (planet-planet)
        - Two message passing layers + BN/Dropout
        - Classification head on 'planet' nodes (2 classes)
        """
        def __init__(self, in_dims: Dict[str, int], hidden_dim=64, dropout=0.3):
                super().__init__()
                self.hidden_dim = hidden_dim
                self.dropout = dropout

                # Input projections per node type
                self.lin_in = nn.ModuleDict({
                        ntype: nn.Linear(in_dim, hidden_dim) for ntype, in_dim in in_dims.items()
                })

                # BatchNorm per node type
                self.bn1 = nn.ModuleDict({ntype: nn.BatchNorm1d(hidden_dim) for ntype in in_dims})
                self.bn2 = nn.ModuleDict({ntype: nn.BatchNorm1d(hidden_dim) for ntype in in_dims})

                # Definition of convolutions per relation
                # Layer 1
                self.conv1 = HeteroConv({
                        ("star","hosts","planet"): SAGEConv((-1, -1), hidden_dim),
                        ("planet","hosted_by","star"): SAGEConv((-1, -1), hidden_dim),
                        ("planet","in_system","planet"): SAGEConv((-1, -1), hidden_dim),
                        ("star","nearby","star"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=1, beta=True),
                        ("planet","ephemeris","planet"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=3, beta=True),
                }, aggr="sum")

                # Layer 2
                self.conv2 = HeteroConv({
                        ("star","hosts","planet"): SAGEConv((-1, -1), hidden_dim),
                        ("planet","hosted_by","star"): SAGEConv((-1, -1), hidden_dim),
                        ("planet","in_system","planet"): SAGEConv((-1, -1), hidden_dim),
                        ("star","nearby","star"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=1, beta=True),
                        ("planet","ephemeris","planet"): TransformerConv((-1, -1), hidden_dim, heads=1, edge_dim=3, beta=True),
                }, aggr="sum")

                # Classification head for planet
                self.head_planet = nn.Linear(hidden_dim, 2)

        def forward(self, x_dict, edge_index_dict, edge_attr_dict=None, return_embeddings=False):
                # Initial projection
                #h = {ntype: F.relu(self.lin_inntype) for ntype, x in x_dict.items()}
                h = {ntype: F.relu(self.lin_in[ntype](x)) for ntype, x in x_dict.items()}

                # Layer 1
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

                # Layer 2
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
                # Logits on planet
                logits_planet = self.head_planet(h2["planet"])

                if return_embeddings:
                        return logits_planet, h2  # h2 contains embeddings per type; in particular h2["planet"]
                return logits_planet

# Initialize model
in_dims = {
        "star": data_train["star"].x.size(1),
        "planet": data_train["planet"].x.size(1),
}
model = HeteroSAGETransformer(in_dims, hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(DEVICE)

# Loss with class weighting (for imbalance)
y_train_np = data_train["planet"].y[train_labeled_in_sub].cpu().numpy()
num_pos = int((y_train_np == 1).sum())
num_neg = int((y_train_np == 0).sum())
pos_weight = num_neg / max(num_pos, 1)
class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# Move tensors to device for each split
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

print("\nTraining...")
for epoch in range(1, EPOCHS+1):
        model.train()
        optimizer.zero_grad()
        loss_train, acc_train, _ = forward_pass(data_train, train_labeled_in_sub)
        if loss_train is None:
                raise RuntimeError("No labeled nodes in the training subgraph.")
        loss_train.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
                loss_val, acc_val, _ = forward_pass(data_val, val_labeled_in_sub)

        scheduler.step(loss_val.item())
        print(f"Epoch {epoch:03d} | TrainLoss={loss_train.item():.4f} Acc={acc_train:.4f} "
                    f"| ValLoss={loss_val.item():.4f} Acc={acc_val:.4f}")

        if loss_val.item() + 1e-5 < best_val_loss:
                best_val_loss = loss_val.item()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
        else:
                no_improve += 1
                if no_improve >= PATIENCE:
                        print("Early stopping due to patience.")
                        break

# Load best state
if best_state is not None:
        model.load_state_dict(best_state)
# ======================================================
# Export artifacts for PRODUCTION (weights + preproc + meta)
# ======================================================
from joblib import dump

# 1) Directories
PREPROC_DIR = os.path.join(SAVE_DIR, "preproc")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PREPROC_DIR, exist_ok=True)

# 2) Save WEIGHTS (checkpoint format with basic metadata)
checkpoint = {
        "state_dict": best_state if best_state is not None else model.state_dict(),
        "in_dims": in_dims,            # {"star": int, "planet": int}
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
}
torch.save(checkpoint, os.path.join(SAVE_DIR, "model_state.pt"))
print(f"[Export] Weights saved at: {os.path.join(SAVE_DIR, 'model_state.pt')}")

# 3) Save PREPROCESSORS (avoid drift and leakage in production)
dump(imp_star,   os.path.join(PREPROC_DIR, "imp_star.pkl"))
dump(scl_star,   os.path.join(PREPROC_DIR, "scl_star.pkl"))
dump(imp_planet, os.path.join(PREPROC_DIR, "imp_planet.pkl"))
dump(scl_planet, os.path.join(PREPROC_DIR, "scl_planet.pkl"))
print(f"[Export] Preprocessors saved at: {PREPROC_DIR}")

# 4) Save useful METADATA for inference
meta = {
        "csv_path_used_to_fit_preproc": CSV_PATH,
        "star_feat_cols": star_feat_cols,      # effective columns used
        "planet_feat_cols": planet_feat_cols,  # effective columns used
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
print(f"[Export] Metadata saved at: {os.path.join(SAVE_DIR, 'meta_infer.json')}")



# =========================
# Test evaluation
# =========================

model.eval()
with torch.no_grad():
        _, _, preds_test = forward_pass(data_test, test_labeled_in_sub)

y_test = data_test["planet"].y[test_labeled_in_sub].detach().cpu().numpy()
y_pred = preds_test[test_labeled_in_sub].detach().cpu().numpy()

print("\nTest results")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["FALSE POSITIVE","CONFIRMED"]))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)

# =========================
# Export planet embeddings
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

print("\nExtracting planet embeddings for each split...")
emb_train = get_planet_embeddings(data_train)
emb_val   = get_planet_embeddings(data_val)
emb_test  = get_planet_embeddings(data_test)

# Save to CSV (aligned to subgraph: order of planets in data_[split]["planet"].x)
pd.DataFrame(emb_train).to_csv(os.path.join(SAVE_DIR, "emb_planet_train.csv"), index=False)
pd.DataFrame(emb_val).to_csv(os.path.join(SAVE_DIR, "emb_planet_val.csv"), index=False)
pd.DataFrame(emb_test).to_csv(os.path.join(SAVE_DIR, "emb_planet_test.csv"), index=False)

print(f"Embeddings saved at: {SAVE_DIR}")

# =========================
#  Concate embeddings with tabular features
# =========================

def invert_map(old2new: np.ndarray) -> Dict[int, int]:
        inv = {}
        for old_idx, new_idx in enumerate(old2new):
                if new_idx >= 0:
                        inv[int(new_idx)] = int(old_idx)
        return inv

inv_train = invert_map(map_train["planet"])
inv_val   = invert_map(map_val["planet"])
inv_test  = invert_map(map_test["planet"])

# Export original indices per embedding row (to allow 'join' with your tabular dataframe)
pd.DataFrame({"planet_index_original": [inv_train[i] for i in range(len(emb_train))]}).to_csv(
        os.path.join(SAVE_DIR, "emb_train_index_map.csv"), index=False)
pd.DataFrame({"planet_index_original": [inv_val[i] for i in range(len(emb_val))]}).to_csv(
        os.path.join(SAVE_DIR, "emb_val_index_map.csv"), index=False)
pd.DataFrame({"planet_index_original": [inv_test[i] for i in range(len(emb_test))]}).to_csv(
        os.path.join(SAVE_DIR, "emb_test_index_map.csv"), index=False)

print("Original indices saved to facilitate merging with the tabular dataset.")
