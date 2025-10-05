import os
import math
import numpy as np
def angular_separation_arcsec(ra1_deg, dec1_deg, ra2_deg, dec2_deg) -> float:
    """Separación angular aproximada en arcsec (para pequeñas separaciones)."""
    # Aproximación euclídea en la esfera: válido para separaciones pequeñas.
    dra = (ra2_deg - ra1_deg) * math.cos(math.radians((dec1_deg + dec2_deg) / 2.0))
    ddec = (dec2_deg - dec1_deg)
    sep_deg = math.hypot(dra, ddec)
    return sep_deg * 3600.0

def folded_epoch_diff_hours(T0i_days, Pi_days, T0j_days, Pj_days) -> float:
    """
    Diferencia de época 'efectiva' basada en fase de j en T0i:
    phase = ((T0i - T0j) / Pj) mod 1 -> distancia a entero -> * Pj (en días), convertimos a horas.
    """
    if np.isnan(T0i_days) or np.isnan(T0j_days) or np.isnan(Pi_days) or np.isnan(Pj_days):
        return np.inf
    if Pj_days <= 0:
        return np.inf
    phase = ((T0i_days - T0j_days) / Pj_days) % 1.0
    phase = min(phase, 1.0 - phase)
    delta_days = phase * Pj_days
    return float(delta_days * 24.0)

def masks_for_split(split_kepids: set):
    # estrellas del split
    star_mask = np.array([int(k) in split_kepids for k in stars_df["kepid"].astype(int).values], dtype=bool)
    # planetas del split: incluye todos los KOIs (labeled y CANDIDATE) de esos kepid
    planet_mask = np.array([int(k) in split_kepids for k in planets_df["kepid"].astype(int).values], dtype=bool)
    # y dentro de ellos, quiénes están etiquetados
    planet_labeled_mask = planet_mask & labeled_mask
    return star_mask, planet_mask, planet_labeled_mask