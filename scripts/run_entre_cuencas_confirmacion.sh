#!/usr/bin/env bash
# Confirmacion del experimento entre cuencas (protocolo, apartado 8): UNA sola
# vez, con todo congelado. Evalua en los test de destino exactamente los mismos
# modelos y calculos que en desarrollo:
#   Izas -> Davos: test de Davos (2024-2026)
#   Davos -> Izas: Izas 2025-26 (exige la enmienda del protocolo y las teselas
#                  de 2025-26; config configs/entre_cuencas/ec_izas_2026.yaml)
# Antes de ejecutar hace falta results/entre_cuencas/CONGELADO.json, que se
# escribe al congelar (registro fechado en el protocolo): commit = HEAD y
# codigo sin cambios. scripts/entre_cuencas_eval.py lo comprueba en cada
# llamada (--confirmacion); sin el no se lee ningun dato de test.
#
#   bash scripts/run_entre_cuencas_confirmacion.sh   (log: results/entre_cuencas/logs/confirmacion.out)
#   CONF_SOLO=davos ...  solo Izas -> Davos (si Izas 2025-26 no esta lista)
#
# Salta evaluaciones ya hechas (resumen.json), de modo que un fallo se puede
# reanudar sin repetir nada; no hay segunda confirmacion.
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
W=$OUT/weights
EV=$OUT/eval
DV=configs/entre_cuencas/ec_davos_B_s42.yaml
IZ26=configs/entre_cuencas/ec_izas_2026.yaml
SEEDS="7 42 123"
FALLOS=0

[ -f $OUT/CONGELADO.json ] || { echo "NO: falta $OUT/CONGELADO.json"; exit 2; }
for r in ec_izas_B ec_davos_B ec_izas_rel ec_davos_rel ec_conj; do
  for s in $SEEDS; do
    [ -f "$W/${r}_s$s.pth" ] || { echo "NO: faltan los pesos de ${r}_s$s"; exit 2; }
    # _last.pth se escribe al terminar el entrenamiento: sin el, la red aun entrena
    [ -f "$W/${r}_s${s}_last.pth" ] || { echo "NO: ${r}_s$s no ha terminado de entrenar"; exit 2; }
  done
done

ev() {  # modelo datos [norma] [config-modelo]; un reintento
  local m=$1 d=$2 n=${3:-} cm=${4:-}
  local dest; dest=$(grep -q 'source: lidar' "$d" && echo izas || echo davos)
  local et="${dest}_test_$(basename "$d" .yaml)${n:+_norma_$n}"
  local nombre; nombre=$(basename "$m" .pth)
  local args=(--modelo "$m" --datos "$d" --split test --confirmacion)
  [ -n "$n" ] && args+=(--norma "$n")
  [ -n "$cm" ] && args+=(--config-modelo "$cm")
  for intento in 1 2; do
    [ -f "$EV/${nombre}__${et}/resumen.json" ] && { [ $intento = 1 ] && echo "ya: $nombre $et"; return; }
    local salida; salida=$($PY scripts/entre_cuencas_eval.py "${args[@]}" 2>&1 | grep -E '^\{|Traceback|Error|NO:')
    echo "$salida"
    # el candado se niega: no tiene sentido reintentar nada
    echo "$salida" | grep -q '^NO:' && { echo "STOP: candado de la confirmacion"; exit 2; }
    [ -f "$EV/${nombre}__${et}/resumen.json" ] && return
    echo "FALLO (intento $intento) $nombre $et"; sleep 60
  done
  FALLOS=$((FALLOS + 1))
}

bloque() {  # destino datos norma-del-origen
  local destino=$1 d=$2 norma=$3 origen
  origen=$([ "$destino" = davos ] && echo izas || echo davos)
  echo "[$(date '+%F %T')] confirmacion $origen -> $destino ($d)"
  # paso 1 (decide): red B transferida, RF y mejor canal del origen
  for s in $SEEDS; do ev ec_${origen}_B_s$s $d; done
  ev rf_$origen $d; ev canal_$origen $d
  # sensibilidad a la normalizacion (constantes del origen)
  for s in $SEEDS; do ev ec_${origen}_B_s$s $d $norma; done
  ev rf_$origen $d $norma; ev canal_$origen $d $norma
  # paso 2 (no decide): relativa y conjunta
  for s in $SEEDS; do
    ev ec_${origen}_rel_s$s $d
    ev $W/ec_conj_s$s.pth $d "" configs/entre_cuencas/ec_izas_rel_s$s.yaml
  done
  # H3: referencias dentro del destino
  for s in $SEEDS; do ev ec_${destino}_B_s$s $d; ev ec_${destino}_rel_s$s $d; done
  ev rf_$destino $d; ev canal_$destino $d
}

if [ "${CONF_SOLO:-}" != izas ]; then
  bloque davos $DV v3
  echo "[$(date '+%F %T')] nivel de estaciones (Izas -> Davos, test de Davos)"
  $PY scripts/entre_cuencas_nivel_estaciones.py --split test > $OUT/logs/nivel_estaciones_test.log 2>&1 \
    || { echo "FALLO nivel de estaciones (ver logs/nivel_estaciones_test.log)"; FALLOS=$((FALLOS + 1)); }
fi
if [ "${CONF_SOLO:-}" != davos ]; then
  if [ -f "$IZ26" ]; then bloque izas $IZ26 v3_davos_1m
  else echo "NO: falta $IZ26 (Izas 2025-26 sin preparar); Davos -> Izas sin confirmar"; FALLOS=$((FALLOS + 1)); fi
fi
echo "[$(date '+%F %T')] descomposicion del SPAEF (registro del 7-12-2026)"
$PY scripts/entre_cuencas_spaef_componentes.py --split test > $OUT/logs/spaef_componentes_test.log 2>&1   || { echo "FALLO descomposicion del SPAEF"; FALLOS=$((FALLOS + 1)); }
$PY scripts/entre_cuencas_resumen.py --fase confirmacion
echo "[$(date '+%F %T')] fin confirmacion: $FALLOS fallos"
exit $FALLOS
