"""Tabla de validacion del reparto por franjas (scripts/davos_esp_tabla.py) con
el factor de ERA5-Land en lugar del de estaciones IMIS. Mismo codigo y metricas;
solo cambia el escalar por fecha. Las redes son las entrenadas con el factor IMIS.

    python scripts/davos_esp_tabla_val_era5.py [factor_ERA5Land_sd|factor_gradodia_ERA5]
"""
import sys
col = sys.argv[1] if len(sys.argv) > 1 else 'factor_ERA5Land_sd'
src = open('scripts/davos_esp_tabla.py', encoding='utf-8').read()
viejo = "fac = pd.read_csv(f'{ROOT}/factor_imis.csv', dtype={'date': str}).set_index('date').factor"
assert src.count(viejo) == 1 and src.count('davos_esp_tabla_val.csv') == 1
src = src.replace(viejo, f"fac = pd.read_csv('analysis/davos_era5_vs_imis.csv', index_col=0)['{col}']; fac.index = fac.index.astype(str)")
src = src.replace('davos_esp_tabla_val.csv', f'davos_esp_tabla_val_{col}.csv')
exec(compile(src, 'davos_esp_tabla.py', 'exec'), {'__name__': '__main__'})
