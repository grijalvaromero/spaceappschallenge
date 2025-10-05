import os, numpy as np, imageio.v3 as iio
from astropy.io import fits
import re
import lightkurve as lk
import pandas as pd

def list_tpfs(kepid, cadence="long"):
    sr = lk.search_targetpixelfile(f"KIC {kepid}", mission="Kepler", cadence=cadence)
    print(sr)

    # Pasar a pandas si quieres operar cómodo
    df = sr.table.to_pandas()

    # 1) Caso ideal: la tabla trae 'quarter'
    if 'quarter' in df.columns:
        quarters = sorted(pd.to_numeric(df['quarter'], errors='coerce').dropna().astype(int).unique())
    else:
        # 2) Parsear desde 'mission': "Kepler Quarter 01"
        def parse_q(s):
            m = re.search(r'Quarter\s+(\d+)', str(s))
            return int(m.group(1)) if m else None
        quarters = sorted(x for x in (parse_q(s) for s in df['mission']) if x is not None)

    print("Quarters disponibles:", quarters)
    return sr, quarters
def _to_png8(img, p=(5,99.5)):
    lo, hi = np.nanpercentile(img, p)
    x = np.clip((img - lo) / (hi - lo + 1e-12), 0, 1)
    return (x*255).astype(np.uint8)

def download_all_tpfs_as_images(kepid, cadence="long", outdir="kepler_tpfs", quarters_filter=None):
    os.makedirs(outdir, exist_ok=True)
    sr = lk.search_targetpixelfile(f"KIC {kepid}", mission="Kepler", cadence=cadence)
    if len(sr) == 0:
        raise ValueError(f"Sin TPF para KIC {kepid} con cadence={cadence}")

    df = sr.table.to_pandas()

    # Filtro opcional por quarters indicados (lista de ints)
    idxs = range(len(sr))
    if quarters_filter:
        # obtener quarters por fila (desde 'quarter' si existe o parseando 'mission')
        if 'quarter' in df.columns:
            q_by_row = pd.to_numeric(df['quarter'], errors='coerce').astype('Int64')
        else:
            q_by_row = df['mission'].astype(str).str.extract(r'Quarter\s+(\d+)').astype('Int64')[0]
        idxs = [i for i, q in enumerate(q_by_row) if pd.notna(q) and int(q) in quarters_filter]

    written = []
    for i in idxs:
        tpf = sr[i].download()
        if tpf is None:
            continue

        img = np.nanmedian(tpf.flux.value, axis=0)  # 2D

        # Quarter robusto: primero desde TPF; si falta, parsear 'mission' de la fila i
        q = getattr(tpf, "quarter", None)
        if q is None:
            m = re.search(r'Quarter\s+(\d+)', str(df.iloc[i]['mission']))
            q = int(m.group(1)) if m else 0

        base = os.path.join(outdir, f"KIC_{kepid}_Q{q:02d}")

        # PNG “limpio” sin anotaciones
        iio.imwrite(base + ".png", _to_png8(img))
        written.append(base + ".png")

        # FITS con WCS si está disponible
        try:
            hdr = tpf.wcs.to_header()
        except Exception:
            hdr = fits.Header()
        fits.PrimaryHDU(data=img.astype(np.float32), header=hdr).writeto(base + ".fits", overwrite=True)
        written.append(base + ".fits")

        print(f"[ok] Guardado {base}.png/.fits")

    return written

kepid = 10797460
sr, qs = list_tpfs(kepid, cadence="long")   # ya no truena por 'quarter'
paths = download_all_tpfs_as_images(kepid, cadence="long", outdir="tpfs_10797460")