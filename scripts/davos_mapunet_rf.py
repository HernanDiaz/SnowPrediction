"""Reparto espacial de Davos: Random Forest por pixel como referencia sin red.

Mismas 26 variables que la red B, sin normalizar. Objetivo: HS / factor de la
fecha (como Bfac). Entrena con 150 pixeles validos al azar por tesela de las
franjas de entrenamiento y predice la franja de validacion completa.
Guarda results/davos_1m_mapunet/rf/rf_predictions.npz (prediccion
normalizada; la tabla la multiplica por el factor).

    python scripts/davos_esp_rf.py
"""
import os, time
import numpy as np, pandas as pd, yaml, joblib
from sklearn.ensemble import RandomForestRegressor

ROOT = 'dataset_davos_1m_v1'
CH = yaml.safe_load(open('configs/davos_mapunet/resunetpp_davos_mapunet_B_1m_s42_A.yaml'))['data']['channel_indices']
df = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_A.csv', dtype={'date': str})
fac = pd.read_csv(f'{ROOT}/factor_imis_mapunet.csv', dtype={'date': str}).set_index('date').factor
tr = df[df.exp_temporal_split == 'train']; va = pd.read_csv(f'{ROOT}/mapunet_2017_zonas.csv', dtype={'date': str})


def entradas(t):
    x = np.concatenate([np.load(f'{ROOT}/images/{t}'), np.load(f'{ROOT}/sat_v2/{t}').astype(np.float32)])[CH]
    x[x == -9999] = 0
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).reshape(len(CH), -1).T


rng = np.random.default_rng(42)
X, Y = [], []
t0 = time.time()
for t, d in zip(tr.tile_id, tr.date):
    h = np.load(f'{ROOT}/masks/{t}').ravel()
    k = np.flatnonzero(np.isfinite(h))
    if k.size == 0:
        continue
    k = rng.choice(k, min(150, k.size), replace=False)
    X.append(entradas(t)[k]); Y.append(np.maximum(h[k], 0) / fac[d])
X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
print('muestras', X.shape, f'{time.time() - t0:.0f} s', flush=True)
rf = RandomForestRegressor(n_estimators=150, max_depth=15, max_features='log2', min_samples_leaf=1,
                           n_jobs=3, random_state=42).fit(X, Y)
print('entrenado', f'{time.time() - t0:.0f} s', flush=True)
os.makedirs('results/davos_1m_mapunet/rf', exist_ok=True)
joblib.dump(rf, 'results/davos_1m_mapunet/rf/rf.joblib', compress=3)
imp = sorted(zip(rf.feature_importances_, CH), reverse=True)[:8]
print('importancias (canal):', [(c, round(float(i), 3)) for i, c in imp], flush=True)
P = np.empty((len(va), 256, 256), np.float32)
for i, t in enumerate(va.tile_id):
    P[i] = rf.predict(entradas(t)).reshape(256, 256)
    if i % 100 == 0:
        print(i, f'{time.time() - t0:.0f} s', flush=True)
np.savez_compressed('results/davos_1m_mapunet/rf/rf_predictions.npz', preds=P, tile_ids=np.array(list(va.tile_id)))
print('FIN')
