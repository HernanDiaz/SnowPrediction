#!/usr/bin/env bash
# Evaluacion de las semillas adicionales de la red B de Davos (1, 2 y 3;
# registro del 12-12-2026). Espera a que terminen de entrenar, congela
# (CONGELADO_semillas_extra.json) y evalua cada semilla con los mismos calculos
# que las semillas 7, 42 y 123:
#   desarrollo: Izas val, Izas val con la norma de Davos, Davos val, Izas 2025
#   test (post-confirmacion, descriptivo):
#     Davos -> Izas: Izas 2025-26, con la norma de Izas y con la de Davos
#     referencia dentro de Davos: test de Davos (2024-2026)
# Salta evaluaciones ya hechas.
#
#   bash scripts/run_entre_cuencas_semillas_extra_test.sh >> results/entre_cuencas/logs/semillas_extra_test.out 2>&1
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
W=$OUT/weights
EV=$OUT/eval
IZ=configs/entre_cuencas/ec_izas_B_s42.yaml
DV=configs/entre_cuencas/ec_davos_B_s42.yaml
IZ26=configs/entre_cuencas/ec_izas_2026.yaml
CONG=CONGELADO_semillas_extra.json
SEEDS="1 2 3"
FALLOS=0

echo "[$(date '+%F %T')] espera a que terminen las semillas 1-3"
for s in $SEEDS; do
  until [ -f "$W/ec_davos_B_s${s}_last.pth" ]; do
    [ -f "$OUT/PARAR" ] && { echo "NO: parada pedida ($OUT/PARAR); no se evalua"; exit 2; }
    sleep 60
  done
done
sleep 30   # deja terminar al lanzador de entrenamiento

if [ ! -f "$OUT/$CONG" ]; then
  $PY scripts/entre_cuencas_congelar_extra.py \
    --registro "Registro - 12-12-2026: semillas adicionales de la red B de Davos" \
    || { echo "STOP: no se pudo congelar"; exit 2; }
fi

ev() {  # modelo datos split [norma] [confirmacion]; un reintento
  local m=$1 d=$2 s=$3 n=${4:-} conf=${5:-}
  local dest; dest=$(grep -q 'source: lidar' "$d" && echo izas || echo davos)
  local et="${dest}_${s}_$(basename "$d" .yaml)${n:+_norma_$n}"
  local args=(--modelo "$m" --datos "$d" --split "$s")
  [ -n "$n" ] && args+=(--norma "$n")
  [ -n "$conf" ] && args+=(--confirmacion --congelado "$CONG")
  for intento in 1 2; do
    [ -f "$EV/${m}__${et}/resumen.json" ] && { [ $intento = 1 ] && echo "ya: $m $et"; return; }
    local salida; salida=$($PY scripts/entre_cuencas_eval.py "${args[@]}" 2>&1 | grep -E '^\{|Traceback|Error|NO:')
    echo "$salida"
    echo "$salida" | grep -q '^NO:' && { echo "STOP: candado"; exit 2; }
    [ -f "$EV/${m}__${et}/resumen.json" ] && return
    echo "FALLO (intento $intento) $m $et"; sleep 60
  done
  FALLOS=$((FALLOS + 1))
}

for s in $SEEDS; do
  r=ec_davos_B_s$s
  echo "[$(date '+%F %T')] desarrollo $r"
  ev $r $IZ val; ev $r $IZ val v3_davos_1m; ev $r $DV val; ev $r $IZ test
done
for s in $SEEDS; do
  r=ec_davos_B_s$s
  echo "[$(date '+%F %T')] test $r"
  ev $r $IZ26 test "" c; ev $r $IZ26 test v3_davos_1m c; ev $r $DV test "" c
done
echo "[$(date '+%F %T')] fin semillas extra: $FALLOS fallos"
exit $FALLOS
