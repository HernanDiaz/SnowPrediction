"""Evaluacion del experimento entre cuencas (protocolo, apartados 7 y 8, y
concrecion del apartado 11 del 02-12-2026).

Un modelo (red, RF o mejor canal) sobre las teselas de un conjunto de datos de
destino. Guarda las predicciones y calcula:
  * correlacion de Pearson por tesela (pixeles con dato y HS obs > 0,01 m,
    teselas con >= 100), media sin ponderar  [metrica principal]
  * SPAEF por tesela, mismos pixeles
  * correlacion por tesela a 5 y 10 m (bloques con >= mitad con dato, HS obs
    media > 0,01 m, teselas con >= 10 bloques)
  * R2 y MAE con el nivel corregido por fecha (prediccion reescalada a la
    media observada de la fecha sobre esos pixeles), por fecha y en conjunto
    (R2: media de los R2 por fecha; MAE: sobre todos los pixeles)
  * sensibilidad al nivel: media observada x (1 + e), e ~ N(0, s),
    s en {0, .1, .2, .3, .4}, 100 repeticiones por fecha, semilla 0
  * en Izas, ademas, la correlacion por tesela en la zona comun a los 27
    vuelos (solo huella)

Datos de destino: los de una configuracion (--datos), con su normalizacion
salvo --norma (constantes de la cuenca de origen, sensibilidad). El test de
Davos y la temporada 2025-26 de Izas NO se pueden evaluar con este script
(confirmacion, apartado 8: se hara una sola vez y con todo congelado).

    python scripts/entre_cuencas_eval.py --modelo ec_davos_B_s42 \
        --datos configs/entre_cuencas/ec_izas_B_s42.yaml --split val
    --modelo: nombre de red (pesos en results/entre_cuencas/weights/), o
              rf_izas / rf_davos, o canal_izas / canal_davos (mejor canal de esa
              cuenca de origen, scripts/entre_cuencas_mejor_canal.py), o una
              ruta .pth con --config-modelo para modelos anteriores.
--permuta GRUPO (exploratorio, registro del 3-12-2026, 19:00): importancia por
grupos de canales. Los canales del grupo de cada tesela se sustituyen por los
de otra tesela del mismo conjunto (permutacion fija, semilla 0); el resto de
canales y la HS observada no cambian. Grupos (posiciones en la entrada de 26):
topo1 0-4, sx 5-12, topo5 13-17, sat_nieve 18 20 21 22, sat_nubes 19 23 24 25.
Salida: results/entre_cuencas/eval/<modelo>__<etiqueta>/ (tesela.csv,
        fecha.csv, resumen.json) y results/entre_cuencas/pred/<...>.npz
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
from main import _get_paths, _resolve, load_config  # noqa: E402
from data.dataset import load_splits, load_tile  # noqa: E402
from models.unet import build_model  # noqa: E402
from utils.metrics import compute_spaef  # noqa: E402
from entre_cuencas_control_carga import construir  # noqa: E402

OUT = _resolve('results/entre_cuencas')
SIGMAS = (0.0, 0.1, 0.2, 0.3, 0.4)
N_REP = 100
NORMA_CUENCA = {'lidar': 'v3', 'davos': 'v3_davos_1m'}
GRUPOS = {'topo1': [0, 1, 2, 3, 4], 'sx': list(range(5, 13)), 'topo5': list(range(13, 18)),
          'sat_nieve': [18, 20, 21, 22], 'sat_nubes': [19, 23, 24, 25]}


def candado_confirmacion(fichero='CONGELADO.json', modelo=None):
    """La confirmacion (apartado 8) solo se abre si existe
    results/entre_cuencas/CONGELADO.json (lo escribe el usuario al congelar,
    registro del protocolo), su commit es el HEAD actual y el codigo no tiene
    cambios sin comitear. Si no, se detiene sin leer ningun dato de test.
    Las semillas adicionales de la red B de Davos (registro del 12-12-2026)
    tienen su propia congelacion, CONGELADO_semillas_extra.json, que solo abre
    el test para los modelos que lista."""
    import subprocess
    f = os.path.join(OUT, fichero)
    if not os.path.exists(f):
        sys.exit(f'NO: falta results/entre_cuencas/{fichero} (la confirmacion no se ha congelado)')
    import hashlib
    import re
    c = json.load(open(f, encoding='utf-8'))
    com = str(c.get('commit', ''))
    if not re.fullmatch(r'[0-9a-f]{7,40}', com):
        sys.exit(f'NO: commit congelado no valido ({com!r})')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if not head.startswith(com):
        sys.exit(f"NO: el commit congelado ({com}) no es el HEAD ({head[:7]})")
    # codigo: cualquier cambio, tambien ficheros nuevos; CSV del dataset: solo
    # los controlados por git (hay CSV auxiliares fuera de git a proposito)
    sucio = (subprocess.run(['git', 'status', '--porcelain', '--', 'scripts', 'data', 'models', 'training',
                             'utils', 'main.py', 'configs'], capture_output=True, text=True).stdout
             + subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no', '--',
                               'dataset_v4_ms_sx200'], capture_output=True, text=True).stdout).strip()
    if sucio:
        sys.exit('NO: hay cambios sin comitear en el codigo: ' + sucio.replace('\n', '; '))
    # huellas de lo que git no controla (pesos, RF, mejor canal, CSV de Davos...),
    # escritas por scripts/entre_cuencas_congelar.py al congelar
    if 'modelos' in c and modelo not in c['modelos']:
        sys.exit(f'NO: {modelo} no esta en {fichero} (solo {c["modelos"]})')
    huellas = c.get('huellas') or {}
    if not huellas:
        sys.exit('NO: CONGELADO.json sin huellas (usar scripts/entre_cuencas_congelar.py)')
    for p, h in huellas.items():
        if not os.path.exists(p):
            sys.exit(f'NO: falta {p}, congelado con huella')
        d = hashlib.sha256()
        with open(p, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 22), b''):
                d.update(b)
        if d.hexdigest() != h:
            sys.exit(f'NO: {p} ha cambiado desde la congelacion')
    return c


def cuenca_de(config):
    return 'izas' if config['data']['source'] == 'lidar' else 'davos'


# ---------------------------------------------------------------- predictores
class Red:
    def __init__(self, cfg_path, pesos, device):
        c = load_config(cfg_path)
        self.m = build_model(c).to(device).eval()
        self.m.load_state_dict(torch.load(pesos, map_location=device))
        self.device = device

    def __call__(self, x):                      # x: (B, 26, H, W) tensor
        with torch.no_grad():
            return self.m(x.to(self.device)).cpu().numpy()[:, 0]


class RF:
    def __init__(self, path):
        self.rf = joblib.load(path)

    def __call__(self, x):
        x = x.numpy(); b, c, h, w = x.shape
        return self.rf.predict(x.transpose(0, 2, 3, 1).reshape(-1, c)).reshape(b, h, w)


class Canal:
    def __init__(self, path):
        d = json.load(open(path))
        self.c, self.s = int(d['canal']), float(d['signo'])

    def __call__(self, x):
        return self.s * x[:, self.c].numpy()


def predictor(nombre, cfg_modelo, device):
    if nombre.startswith('rf_'):
        return RF(os.path.join(OUT, 'rf', f'{nombre}.joblib')), nombre
    if nombre.startswith('canal_'):
        return Canal(os.path.join(OUT, 'canal', f'{nombre}.json')), nombre
    if nombre.endswith('.pth'):
        return Red(cfg_modelo, nombre, device), os.path.basename(nombre)[:-4]
    return Red(cfg_modelo or f'configs/entre_cuencas/{nombre}.yaml',
               os.path.join(OUT, 'weights', f'{nombre}.pth'), device), nombre


# ---------------------------------------------------------------- zona comun
def zona_comun_izas(root):
    p = os.path.join(OUT, 'zona_comun_izas.npy')
    if os.path.exists(p):
        return np.load(p)
    g = pd.read_csv('data/tile_georef.csv')
    d = pd.read_csv(os.path.join(root, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    g = g[g.tile_id.isin(d.tile_id)]
    H, W = int(g.row_real.max()) + 256, int(g.col_real.max()) + 256
    fechas = sorted(d.date.unique())
    cuenta = np.zeros((H, W), np.int16)
    for f in fechas:
        v = np.zeros((H, W), bool)
        for t, r, c in g[g.tile_id.str.startswith(f)][['tile_id', 'row_real', 'col_real']].values:
            m = load_tile(os.path.join(root, 'masks'), t)
            v[r:r + 256, c:c + 256] |= np.isfinite(m) & (m > -100)
        cuenta += v
    zc = cuenta == len(fechas)
    np.save(p, zc)
    print(f'zona comun de Izas: {int(zc.sum())} pixeles en {len(fechas)} fechas', flush=True)
    return zc


# ---------------------------------------------------------------- metricas
def corr(a, b):
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def bloques(obs, pred, ok, k, min_bloques=10):
    h = (obs.shape[0] // k) * k
    o = np.where(ok, obs, 0.0)[:h, :h].reshape(h // k, k, h // k, k)
    p = np.where(ok, pred, 0.0)[:h, :h].reshape(h // k, k, h // k, k)
    n = ok[:h, :h].reshape(h // k, k, h // k, k).sum((1, 3))
    with np.errstate(all='ignore'):
        mo, mp = o.sum((1, 3)) / n, p.sum((1, 3)) / n
    sel = (n >= k * k / 2) & (mo > 0.01)
    return corr(mo[sel], mp[sel]) if sel.sum() >= min_bloques else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', required=True)
    ap.add_argument('--config-modelo', default=None)
    ap.add_argument('--datos', required=True, help='config cuyos datos se evaluan')
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--norma', default=None, help='norm_version alternativa (sensibilidad)')
    ap.add_argument('--etiqueta', default=None)
    ap.add_argument('--permuta', default=None, choices=sorted(GRUPOS))
    ap.add_argument('--confirmacion', action='store_true',
                    help='abre el test de confirmacion (solo con CONGELADO.json, ver candado_confirmacion)')
    ap.add_argument('--congelado', default='CONGELADO.json',
                    help='fichero de congelacion (CONGELADO_semillas_extra.json para las semillas 1-3 de Davos)')
    a = ap.parse_args()
    if a.confirmacion:
        if a.split != 'test' or a.permuta:
            sys.exit('NO: --confirmacion es solo para --split test, sin permutaciones')
        candado_confirmacion(a.congelado, a.modelo)

    dc = load_config(a.datos)
    dc['data']['root'] = str(_resolve(dc['data']['root']))
    destino = cuenca_de(dc)
    csv, _, _ = _get_paths(dc)
    tr, va, te = load_splits(csv, source=dc['data']['source'], split_type=dc['data']['split_type'])
    df = va if a.split == 'val' else te
    if a.split == 'test':
        anos = sorted(df.year.unique())
        if destino == 'davos' and 'valcomotest' not in csv and 'espacial' not in csv and not a.confirmacion:
            sys.exit('NO: el test de Davos es la confirmacion (apartado 8); no se abre aqui')
        if destino == 'izas' and any(y > 2025 for y in anos) and not a.confirmacion:
            sys.exit('NO: la temporada 2025-26 de Izas es la confirmacion')
    if a.norma:
        dc['data']['norm_version'] = a.norma
    ds = construir(dc, df, True)
    ds.return_valid = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pred_fn, nombre = predictor(a.modelo, a.config_modelo, device)
    es_canal = isinstance(pred_fn, Canal)
    etiq = a.etiqueta or (f'{destino}_{a.split}_{os.path.basename(a.datos)[:-5]}'
                          + (f'_norma_{a.norma}' if a.norma else '')
                          + (f'_perm_{a.permuta}' if a.permuta else ''))
    perm = np.random.default_rng(0).permutation(len(ds)) if a.permuta else None
    od = os.path.join(OUT, 'eval', f'{nombre}__{etiq}'); os.makedirs(od, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'pred'), exist_ok=True)
    print(f'{nombre} -> {etiq}: {len(df)} teselas, {destino} {a.split}', flush=True)

    zc = zona_comun_izas(dc['data']['root']) if destino == 'izas' and dc['data']['source'] == 'lidar' else None
    if zc is not None:
        g = pd.read_csv('data/tile_georef.csv').set_index('tile_id')

    filas, por_fecha, preds = [], {}, {}
    t0, B = time.time(), 8
    for i0 in range(0, len(ds), B):
        items = [ds[i] for i in range(i0, min(i0 + B, len(ds)))]
        x = torch.stack([it[0] for it in items])
        if perm is not None:
            g_ = GRUPOS[a.permuta]
            assert x.shape[1] == 26
            for j in range(len(items)):
                x[j, g_] = ds[int(perm[i0 + j])][0][g_]
        P = pred_fn(x)
        for j, it in enumerate(items):
            t = df.iloc[i0 + j].tile_id; fecha = str(t).split('_')[0]
            obs = it[1][0].numpy().astype(np.float64); v = it[2][0].numpy() > 0
            # el canal normalizado no es una HS: sin recorte a 0 y solo
            # correlaciones (SPAEF y nivel no tienen sentido para el)
            pr = P[j].astype(np.float64) if es_canal else np.maximum(P[j].astype(np.float64), 0.0)
            preds[t] = P[j].astype(np.float16)
            ok = v & (obs > 0.01)
            n = int(ok.sum())
            f = {'tile_id': t, 'date': fecha, 'n': n}
            if n >= 100:
                f['r'] = corr(obs[ok], pr[ok])
                f['spaef'] = np.nan if es_canal else compute_spaef(obs[ok], pr[ok])
                f['r5'] = bloques(obs, pr, v, 5)
                f['r10'] = bloques(obs, pr, v, 10)
                if zc is not None:
                    r, c = int(g.loc[t, 'row_real']), int(g.loc[t, 'col_real'])
                    okc = ok & zc[r:r + 256, c:c + 256]
                    f['n_comun'] = int(okc.sum())
                    f['r_comun'] = corr(obs[okc], pr[okc]) if okc.sum() >= 100 else np.nan
                if es_canal:
                    filas.append(f)
                    continue
                por_fecha.setdefault(fecha, ([], []))
                por_fecha[fecha][0].append(obs[ok].astype(np.float32))
                por_fecha[fecha][1].append(pr[ok].astype(np.float32))
            filas.append(f)
        if (i0 // B) % 50 == 0:
            print(f'  {i0 + len(items)}/{len(ds)} teselas, {time.time() - t0:.0f} s', flush=True)
    if perm is None:
        np.savez_compressed(os.path.join(OUT, 'pred', f'{nombre}__{etiq}.npz'), **preds)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(od, 'tesela.csv'), index=False)

    # nivel corregido por fecha y sensibilidad al nivel. R2: media de los R2
    # por fecha (no se mezcla la varianza entre fechas); MAE: sobre todos los
    # pixeles. Cada repeticion usa un error por fecha.
    rng = np.random.default_rng(0)
    eps = {s: rng.normal(0, s, (len(por_fecha), N_REP)) for s in SIGMAS}
    acc = {s: np.zeros((N_REP, 3)) for s in SIGMAS}     # suma r2 por fecha, suma |e|, n
    F = []
    for k, (fecha, (lo, lp)) in enumerate(sorted(por_fecha.items())):
        o = torch.from_numpy(np.concatenate(lo)).to(device); p = torch.from_numpy(np.concatenate(lp)).to(device)
        mo, mp = float(o.mean()), float(p.mean()); sst = float(((o - mo) ** 2).sum())
        fila = {'date': fecha, 'n_pixeles': int(o.numel()), 'media_obs': mo, 'media_pred': mp,
                'r_fecha': float(torch.corrcoef(torch.stack([o, p]))[0, 1])}
        for s in SIGMAS:
            q = mo * (1 + eps[s][k]) / mp if mp > 0 else np.zeros(N_REP)
            if s == 0.0:
                q = q[:1]
            sse = np.array([float(((o - qq * p) ** 2).sum()) for qq in q])
            ae = np.array([float((o - qq * p).abs().sum()) for qq in q])
            if s == 0.0:
                fila['r2_nivel'] = 1 - sse[0] / sst
                fila['mae_nivel'] = ae[0] / o.numel()
            acc[s][:, 0] += 1 - sse / sst; acc[s][:, 1] += ae; acc[s][:, 2] += o.numel()
        F.append(fila)
    pd.DataFrame(F).to_csv(os.path.join(od, 'fecha.csv'), index=False)
    sens = {}
    for s in SIGMAS:
        r2 = acc[s][:, 0] / len(F); mae = acc[s][:, 1] / acc[s][:, 2]
        sens[s] = {'r2_media': float(r2.mean()), 'r2_p5': float(np.percentile(r2, 5)),
                   'r2_p95': float(np.percentile(r2, 95)), 'mae_media': float(mae.mean()),
                   'mae_p5': float(np.percentile(mae, 5)), 'mae_p95': float(np.percentile(mae, 95))}

    V = T[T.n >= 100]
    res = {'modelo': nombre, 'datos': a.datos, 'split': a.split, 'destino': destino,
           'norma': dc['data']['norm_version'], 'permuta': a.permuta, 'n_teselas': int(len(T)), 'n_teselas_eval': int(len(V)),
           'r_tesela': float(V.r.mean()), 'spaef_tesela': float(V.spaef.mean()),
           'r5_tesela': float(V.r5.mean()), 'r10_tesela': float(V.r10.mean()),
           'r_tesela_por_fecha': V.groupby('date').r.mean().round(4).to_dict(),
           'r2_nivel': sens[0.0]['r2_media'], 'mae_nivel': sens[0.0]['mae_media'],
           'sensibilidad_nivel': {str(s): sens[s] for s in SIGMAS}}
    if zc is not None:
        res['r_tesela_zona_comun'] = float(V.r_comun.mean())
        res['n_teselas_zona_comun'] = int(V.r_comun.notna().sum())
    json.dump(res, open(os.path.join(od, 'resumen.json'), 'w'), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                      if k not in ('r_tesela_por_fecha', 'sensibilidad_nivel')}), flush=True)


if __name__ == '__main__':
    main()
