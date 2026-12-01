import glob, os, numpy as np, rasterio, pandas as pd
fs = sorted(glob.glob('../../Articulo 1/Data/izas/LiDAR/SnowDepth/SD_*_1m.tif'))
B = []
for f in fs:
    with rasterio.open(f) as r: B.append((r.bounds, r.res, r.shape))
print('res', {b[1] for b in B})
L = min(b[0].left for b in B); T = max(b[0].top for b in B); R = max(b[0].right for b in B); Bo = min(b[0].bottom for b in B)
H = int(round(T - Bo)) + 2; W = int(round(R - L)) + 2
st = np.full((len(fs), H, W), np.nan, np.float32)
for i, f in enumerate(fs):
    with rasterio.open(f) as r:
        a = r.read(1).astype(np.float32); nd = r.nodata; b = r.bounds
    v = np.isfinite(a) & (a > -50) & (a < 50)
    if nd is not None: v &= a != nd
    a = np.where(v, np.clip(a, 0, None), np.nan)
    r0 = int(round(T - b.top)); c0 = int(round(b.left - L))
    st[i, r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
val = np.isfinite(st); com = val.all(0)
print('pixeles comunes', int(com.sum()))
out = []
for i, f in enumerate(fs):
    out.append(dict(fecha=os.path.basename(f)[3:11], n_valid=int(val[i].sum()), media_propia=float(np.nanmean(st[i])), media_comun=float(st[i][com].mean()),
                    frac_nieve_comun=float((st[i][com] > 0.01).mean())))
o = pd.DataFrame(out); print(o.round(3).to_string(index=False))
o.to_csv('analysis/izas_media_zona_comun.csv', index=False)
