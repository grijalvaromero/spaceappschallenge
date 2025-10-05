# -*- coding: utf-8 -*-
"""
kepler_tpf_embed.py

Descarga TPFs por KIC (Kepler), construye imágenes multicanal compactas
(MED/OUT/IN/DIFF/STD), aplica upscaling opcional para entrada a CNN,
calcula embeddings por quarter y los agrega para producir un embedding final
listo para concatenarse con datos tabulares.

Requisitos:
    pip install lightkurve torch numpy astropy

Referencias:
- Lightkurve (TPF Kepler): MAST notebooks sobre cómo descargar/usar TPFs.
- MAST Kepler getting started: organización por quarters/cadencias.
- Limitación de recortes Kepler (no hay “cutouts” grandes fuera de TPF): ver issue Lightkurve.

© 2025. Autor: M365 Copilot para Ing. Luis A. G. Romero
"""

from __future__ import annotations
import re
from typing import List, Tuple, Dict, Optional, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Lightkurve / Astropy
import lightkurve as lk


# ----------------------------
#  Utilidades de normalización
# ----------------------------
def _normalize_per_channel(x: np.ndarray, p_low: float = 5.0, p_high: float = 99.5) -> np.ndarray:
    """
    Normaliza un mapa 2D por percentiles robustos a [0,1].
    """
    lo, hi = np.nanpercentile(x, [p_low, p_high])
    den = (hi - lo) if (hi - lo) > 1e-12 else 1.0
    y = np.clip((x - lo) / den, 0.0, 1.0)
    return y.astype(np.float32)


# ----------------------------
#  CNN compacta para TPFs
# ----------------------------
class TinyCNN(nn.Module):
    """
    CNN pequeña para sellos TPF (H,W ~ 4-8 px). No usa strides agresivos;
    Global Average Pool al final -> embedding.
    """
    def __init__(self, in_ch: int = 5, emb_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.head = nn.Linear(64, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        return: (B, emb_dim)
        """
        h = self.features(x)         # (B,64,H,W)
        h = h.mean(dim=(2,3))        # Global Average Pool -> (B,64)
        z = self.head(h)             # (B,emb_dim)
        return z


# ---------------------------------------
#  Conversión TPF -> imagen multicanal
# ---------------------------------------
def tpf_to_multichannel_image(
    tpf,
    period_days: float,
    t0_bkjd: float,
    dur_hours: float = 3.0,
    channels: Tuple[str, ...] = ("MED", "OUT", "IN", "DIFF", "STD"),
    norm_percentiles: Tuple[float, float] = (5.0, 99.5)
) -> np.ndarray:
    """
    Convierte un KeplerTargetPixelFile en un stack multicanal (C,H,W) con:
    - MED : mediana global
    - OUT : mediana fuera de tránsito
    - IN  : mediana en tránsito
    - DIFF: IN - OUT
    - STD : desviación estándar temporal

    Args
    ----
    tpf: objeto de Lightkurve (KeplerTargetPixelFile)
    period_days: periodo (días) del KOI
    t0_bkjd: época T0 en BKJD (BJD - 2454833)
    dur_hours: duración aproximada del tránsito (horas) para la máscara temporal
    channels: tuple con nombres de canales a incluir
    norm_percentiles: (p_low, p_high) para normalización robusta por canal

    Returns
    -------
    X : np.ndarray con shape (C,H,W), valores float32 en [0,1]
    """
    assert hasattr(tpf, "flux"), "El TPF no contiene 'flux'"
    F = tpf.flux.value  # (T,H,W) en e-/s o similar

    if F.ndim != 3:
        raise ValueError(f"Flux con shape inesperada: {F.shape}")

    # Tiempo en BKJD
    # tpf.time es astropy Time con formato bkjd; value -> días
    t = tpf.time.value
    if (period_days is None) or not np.isfinite(period_days) or (period_days <= 0):
        # Sin periodo válido: usa máscaras vacías -> IN/OUT ~ MED
        in_mask = np.zeros_like(t, dtype=bool)
        out_mask = np.ones_like(t, dtype=bool)
    else:
        phase = ((t - t0_bkjd) / max(period_days, 1e-12)) % 1.0
        duty = (dur_hours / 24.0) / max(period_days, 1e-12)  # fracción de fase
        # Ventana centrada (aprox. +-dur/2):
        half = duty / 2.0
        in_mask = (phase <= half) | (phase >= (1.0 - half))
        out_mask = ~in_mask

        # fallback si la ventana es demasiado pequeña y no capta nada
        if in_mask.sum() == 0:
            in_mask = np.zeros_like(t, dtype=bool)
        if out_mask.sum() == 0:
            out_mask = np.ones_like(t, dtype=bool)

    # Canales base
    MED = np.nanmedian(F, axis=0)
    OUT = np.nanmedian(F[out_mask], axis=0) if out_mask.any() else MED
    IN  = np.nanmedian(F[in_mask],  axis=0) if in_mask.any()  else MED
    DIFF = IN - OUT
    STD  = np.nanstd(F, axis=0)

    maps: Dict[str, np.ndarray] = {
        "MED": MED, "OUT": OUT, "IN": IN, "DIFF": DIFF, "STD": STD
    }

    p_low, p_high = norm_percentiles
    stack = []
    for ch in channels:
        if ch not in maps:
            raise ValueError(f"Canal desconocido: {ch}")
        stack.append(_normalize_per_channel(maps[ch], p_low, p_high))

    X = np.stack(stack, axis=0)  # (C,H,W)
    return X


# ---------------------------------------
#  Clase principal de embeddings por KIC
# ---------------------------------------
class KeplerTPFEmbedder:
    """
    Pipeline de embeddings por KIC usando TPFs de Kepler:
        - Descarga TPFs por quarter
        - Convierte a imágenes multicanal (C,H,W)
        - Escala opcionalmente (nearest) a tamaño destino
        - CNN pequeña para embedding por quarter
        - Agrega (mean o max) -> embedding final

    Ejemplo:
        embedder = KeplerTPFEmbedder(emb_dim=64, target_hw=(24,24))
        z_kic, per_q = embedder.embed_kic(
            kepid=10797460, period_days=9.488, t0_bkjd=170.53875
        )
    """

    def __init__(
        self,
        in_channels: int = 5,
        emb_dim: int = 64,
        cnn: Optional[nn.Module] = None,
        device: Optional[str] = None,
        target_hw: Optional[Tuple[int, int]] = None,
        upscale_factor: Optional[int] = None,
        aggregate: Literal["mean", "max"] = "mean",
        dropout: float = 0.2
    ):
        """
        Args
        ----
        in_channels : número de canales esperados por la CNN
        emb_dim     : dimensión del embedding
        cnn         : red opcional; si None se usa TinyCNN(in_channels, emb_dim)
        device      : 'cuda' | 'mps' | 'cpu' | None (auto)
        target_hw   : tamaño destino (H,W) para escalado (nearest), opcional
        upscale_factor : factor entero de escalado (exclusive con target_hw)
        aggregate  : 'mean' o 'max' para agregar embeddings por quarter
        dropout     : dropout en la CNN por defecto
        """
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        self.aggregate = aggregate

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        self.model = cnn if cnn is not None else TinyCNN(in_ch=in_channels, emb_dim=emb_dim, dropout=dropout)
        self.model.to(self.device)
        self.model.eval()

        if target_hw is not None and upscale_factor is not None:
            raise ValueError("Usa 'target_hw' o 'upscale_factor', no ambos.")
        self.target_hw = target_hw
        self.upscale_factor = upscale_factor

    # ---------- Helpers ----------
    @staticmethod
    def _parse_quarter_from_mission(mission: str) -> Optional[int]:
        m = re.search(r"Quarter\s+(\d+)", str(mission))
        return int(m.group(1)) if m else None

    @staticmethod
    def bkjd_from_row(row: dict) -> Optional[float]:
        """
        Intenta unificar T0 en BKJD a partir de una fila del CSV (opcional).
        Si no existe, devuelve None.
        """
        BKJD_OFFSET = 2454833.0
        # preferimos koi_time0 (BJD) si existe; si no, koi_time0bk (BKJD)
        t0 = None
        if "koi_time0" in row and row["koi_time0"] is not None:
            try:
                t0 = float(row["koi_time0"]) - BKJD_OFFSET
            except Exception:
                pass
        if (t0 is None) and ("koi_time0bk" in row) and (row["koi_time0bk"] is not None):
            try:
                t0 = float(row["koi_time0bk"])
            except Exception:
                pass
        return t0

    @staticmethod
    def _to_torch_bchw(x: np.ndarray) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Se esperaba (C,H,W), recibido {x.shape}")
        return torch.from_numpy(x).unsqueeze(0)  # (1,C,H,W)

    def _maybe_upscale(self, xt: torch.Tensor) -> torch.Tensor:
        """
        xt: (B,C,H,W)  -> nearest a tamaño objetivo o factor.
        """
        if self.target_hw is None and (self.upscale_factor is None or self.upscale_factor == 1):
            return xt
        if self.target_hw is not None:
            return F.interpolate(xt, size=self.target_hw, mode="nearest")
        else:
            return F.interpolate(xt, scale_factor=self.upscale_factor, mode="nearest")

    def _aggregate(self, Z: List[torch.Tensor]) -> torch.Tensor:
        """
        Agrega embeddings (Q, D) con mean o max -> (D,)
        """
        if len(Z) == 0:
            # sin quarters válidos: embedding cero
            return torch.zeros(self.emb_dim, dtype=torch.float32, device=self.device)
        Zt = torch.stack(Z, dim=0)  # (Q,D)
        if self.aggregate == "max":
            return Zt.max(dim=0).values
        return Zt.mean(dim=0)

    # ---------- API pública ----------
    @torch.no_grad()
    def embed_kic(
        self,
        kepid: int,
        period_days: Optional[float],
        t0_bkjd: Optional[float],
        dur_hours: float = 3.0,
        cadence: Literal["long", "short"] = "long",
        channels: Tuple[str, ...] = ("MED", "OUT", "IN", "DIFF", "STD"),
        norm_percentiles: Tuple[float, float] = (5.0, 99.5),
        quarters_filter: Optional[List[int]] = None
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """
        Descarga TPFs del KIC, construye imágenes multicanal, calcula embeddings
        por quarter y devuelve (embedding_agregado, {quarter: embedding}).

        Args
        ----
        kepid           : ID de Kepler (KIC)
        period_days     : periodo del KOI en días (si None, IN/OUT ~ MED)
        t0_bkjd         : T0 en BKJD (si None, IN/OUT ~ MED)
        dur_hours       : duración aproximada del tránsito en horas
        cadence         : 'long' (30 min) o 'short' (1 min)
        channels        : canales a incluir
        norm_percentiles: (p_low, p_high) para normalización
        quarters_filter : si se pasa, restringe a esos quarters (lista ints)

        Returns
        -------
        z_final : np.ndarray (emb_dim,)
        per_quarter : dict {quarter: np.ndarray (emb_dim,)}
        """
        # 1) buscar TPFs
        sr = lk.search_targetpixelfile(f"KIC {int(kepid)}", mission="Kepler", cadence=cadence)
        if len(sr) == 0:
            # sin TPFs -> embedding cero
            z0 = torch.zeros(self.emb_dim, dtype=torch.float32, device=self.device)
            return z0.cpu().numpy(), {}

        df = sr.table.to_pandas()
        # construir lista de índices a procesar con filtro de quarters si aplica
        idxs = list(range(len(sr)))
        if quarters_filter:
            # intenta usar 'quarter'; si no existe, parsea 'mission'
            if "quarter" in df.columns:
                qcol = df["quarter"].astype("Int64")
            else:
                qcol = df["mission"].astype(str).str.extract(r"Quarter\s+(\d+)").astype("Int64")[0]
            idxs = [i for i, q in enumerate(qcol) if (q is not None) and (not np.isnan(q)) and (int(q) in quarters_filter)]

        Z: List[torch.Tensor] = []
        per_q: Dict[int, np.ndarray] = {}

        # 2) loop quarters
        for i in idxs:
            tpf = sr[i].download()
            if tpf is None or not hasattr(tpf, "flux"):
                continue
            try:
                X = tpf_to_multichannel_image(
                    tpf, period_days=period_days if period_days is not None else np.nan,
                    t0_bkjd=t0_bkjd if t0_bkjd is not None else 0.0,
                    dur_hours=dur_hours, channels=channels, norm_percentiles=norm_percentiles
                )  # (C,H,W)
            except Exception:
                continue

            if X.shape[0] != self.in_channels:
                raise ValueError(f"Canales {X.shape[0]} != in_channels={self.in_channels}. "
                                 f"Inicializa el embedder con in_channels={X.shape[0]} o ajusta 'channels'.")

            xt = self._to_torch_bchw(X).to(self.device)   # (1,C,H,W)
            xt = self._maybe_upscale(xt)                  # (1,C,H*,W*)
            z = self.model(xt)                            # (1,D)
            z = z.squeeze(0)                              # (D,)
            # quarter robusto
            q = getattr(tpf, "quarter", None)
            if q is None:
                q = self._parse_quarter_from_mission(df.iloc[i]["mission"])
                q = int(q) if q is not None else -1

            Z.append(z)
            per_q[int(q)] = z.detach().cpu().numpy()

        # 3) agregación
        z_final = self._aggregate(Z)                      # (D,)
        return z_final.detach().cpu().numpy(), per_q