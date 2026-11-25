#!/usr/bin/env bash
# Paso 4: espera al paso 3 y evalua B y Bclim (semilla 42) en VALIDACION;
# despues combinacion aditiva y multiplicativa en validacion. No toca el test.
PY=../../.venv/Scripts/python.exe
while [ ! -f results_davos_paso3.fin ]; do sleep 120; done
for M in B Bclim; do
  N=resunetpp_davos_${M}_1m_s42
  $PY main.py --config configs/davos_val/$N.yaml --mode evaluate > results_davos_${N}_val.log 2>&1
done
V=results/davos_1m_val
for SUF in "" "_last"; do
  $PY scripts/davos_combinacion.py --seeds 42 \
    --red "$V/resunetpp_davos_B_1m_s{seed}/resunetpp_davos_B_1m_s{seed}" \
    --clim $V/climatologia_sola/climatologia_sola --sufijo "$SUF" \
    --out analysis/davos_val_combinacion_B_1m${SUF}.json > results_davos_paso4_comb${SUF}.log 2>&1
done
echo FIN > results_davos_paso4.fin
