#!/usr/bin/env bash
# Evaluaciones de UNA red del experimento entre cuencas (peso best-val). La
# llama scripts/run_entre_cuencas_todo.sh justo despues de entrenarla, en
# serie, para que entrenamiento y evaluacion nunca coincidan en memoria
# (registro del protocolo del 2-12-2026). Solo validacion y, en Izas, el test
# 2025 (descriptivo); el test de Davos solo como validacion-como-test (control
# de reproduccion, csv valcomotest). Salta evaluaciones ya hechas.
#
# Redes relativas y conjunta: la salida es HS / media de la fecha. Todas las
# metricas (correlacion, SPAEF, nivel corregido por fecha) son invariantes a
# multiplicar la prediccion por una constante positiva por fecha, asi que no
# hace falta reescalar.
#
#   bash scripts/run_entre_cuencas_eval_redes.sh ec_davos_B_s42
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
W=results/entre_cuencas/weights
EV=results/entre_cuencas/eval
IZ=configs/entre_cuencas/ec_izas_B_s42.yaml
DV=configs/entre_cuencas/ec_davos_B_s42.yaml
r=$1
FALLOS=0

ev() {  # modelo datos split [norma] [config-modelo] [grupo permutado]; un reintento
  local m=$1 d=$2 s=$3 n=${4:-} cm=${5:-} pg=${6:-}
  local dest; dest=$(grep -q 'source: lidar' "$d" && echo izas || echo davos)
  local et="${dest}_${s}_$(basename "$d" .yaml)${n:+_norma_$n}${pg:+_perm_$pg}"
  local nombre; nombre=$(basename "$m" .pth)
  local args=(--modelo "$m" --datos "$d" --split "$s")
  [ -n "$n" ] && args+=(--norma "$n")
  [ -n "$cm" ] && args+=(--config-modelo "$cm")
  [ -n "$pg" ] && args+=(--permuta "$pg")
  for intento in 1 2; do
    [ -f "$EV/${nombre}__${et}/resumen.json" ] && { [ $intento = 1 ] && echo "ya: $nombre $et"; return; }
    $PY scripts/entre_cuencas_eval.py "${args[@]}" 2>&1 | grep -E '^\{|Traceback|Error|NO:'
    [ -f "$EV/${nombre}__${et}/resumen.json" ] && return
    echo "FALLO (intento $intento) $nombre $et"; sleep 120
  done
  FALLOS=$((FALLOS + 1))
}

repro() {  # control de reproduccion con main.py (metricas registradas)
  local cfg=$1 out=$2
  [ -f "$out" ] && grep -q "R2" "$out" && return
  $PY main.py --config "$cfg" --mode evaluate > "$out" 2>&1
  tr '\r' '\n' < "$out" | grep -E '^\s+(R2|SPAEF)\s+:' | head -2 | sed "s#^#$(basename "$cfg" .yaml) #"
}

echo "[$(date '+%F %T')] evalua $r"
s=${r##*_s}
case $r in
  ec_izas_B_s*)
    repro configs/entre_cuencas/$r.yaml results/entre_cuencas/logs/repro_$r.log
    ev $r $DV val; ev $r $DV val v3; ev $r $IZ val; ev $r $IZ test
    # sensibilidad a la epoca (registro del 3-12-2026; no decide)
    ev $W/${r}_last.pth $DV val "" configs/entre_cuencas/$r.yaml
    ev $W/${r}_last.pth $IZ val "" configs/entre_cuencas/$r.yaml ;;
  ec_davos_B_s*)
    repro configs/entre_cuencas/ec_davos_B_valcomotest_s$s.yaml results/entre_cuencas/logs/repro_$r.log
    ev $r $IZ val; ev $r $IZ val v3_davos_1m; ev $r $DV val; ev $r $IZ test
    # sensibilidad a la epoca (registro del 3-12-2026; no decide)
    ev $W/${r}_last.pth $IZ val "" configs/entre_cuencas/$r.yaml
    ev $W/${r}_last.pth $DV val "" configs/entre_cuencas/$r.yaml ;;
  ec_izas_esp_B_s*|ec_davos_esp_B_s*)
    b=${r#ec_}; b=${b%%_*}
    ev $r configs/entre_cuencas/ec_${b}_esp_B_s42.yaml val ;;
  ec_izas_rel_s*)
    ev $r $DV val; ev $r $IZ val; ev $r $IZ test ;;
  ec_davos_rel_s*)
    ev $r $IZ val; ev $r $DV val; ev $r $IZ test ;;
  ec_conj_s*)
    cm=configs/entre_cuencas/ec_izas_rel_s$s.yaml
    ev $W/$r.pth $IZ val "" $cm; ev $W/$r.pth $DV val "" $cm; ev $W/$r.pth $IZ test "" $cm ;;
  # exploratorios (registros del 3-12-2026, 19:00 y 21:10; no deciden)
  ec_izas_sinsolape_B_s*)
    ev $r $DV val; ev $r $IZ val; ev $r $IZ test ;;
  ec_davos_n1074_B_s*)
    ev $r $IZ val; ev $r $DV val; ev $r $IZ test ;;
  importancia_ec_izas_B_s*|importancia_ec_davos_B_s*)
    m=${r#importancia_}
    for g in topo1 sx topo5 sat_nieve sat_nubes; do
      ev $m $IZ val "" "" $g; ev $m $DV val "" "" $g
    done ;;
  *) echo "red desconocida: $r"; exit 2 ;;
esac
echo "[$(date '+%F %T')] fin evaluacion $r: $FALLOS fallos"
exit $FALLOS
