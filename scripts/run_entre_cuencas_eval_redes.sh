#!/usr/bin/env bash
# Evaluaciones de las redes del experimento entre cuencas, en el orden en que
# terminan las colas de entrenamiento (run_entre_cuencas.sh y _paso2.sh).
# Espera a que exista el peso _last de cada red (= entrenamiento terminado) y
# evalua el peso best-val. Solo validacion y, en Izas, el test 2025
# (descriptivo); el test de Davos solo como validacion-como-test (control de
# reproduccion, csv valcomotest). Salta evaluaciones ya hechas.
#
# Redes relativas y conjunta: la salida es HS / media de la fecha. Todas las
# metricas (correlacion, SPAEF, nivel corregido por fecha) son invariantes a
# multiplicar la prediccion por una constante positiva por fecha, asi que no
# hace falta reescalar.
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
W=results/entre_cuencas/weights
EV=results/entre_cuencas/eval
LOG=results/entre_cuencas/logs/eval_redes.log
IZ=configs/entre_cuencas/ec_izas_B_s42.yaml
DV=configs/entre_cuencas/ec_davos_B_s42.yaml

espera() { until [ -f "$W/$1_last.pth" ]; do sleep 300; done; sleep 60; }

ev() {  # modelo datos split [norma] [config-modelo]
  local m=$1 d=$2 s=$3 n=${4:-} cm=${5:-}
  local dest; dest=$(grep -q 'source: lidar' "$d" && echo izas || echo davos)
  local et="${dest}_${s}_$(basename "$d" .yaml)${n:+_norma_$n}"
  local nombre; nombre=$(basename "$m" .pth)
  [ -f "$EV/${nombre}__${et}/resumen.json" ] && { echo "ya: $nombre $et"; return; }
  local args=(--modelo "$m" --datos "$d" --split "$s")
  [ -n "$n" ] && args+=(--norma "$n")
  [ -n "$cm" ] && args+=(--config-modelo "$cm")
  $PY scripts/entre_cuencas_eval.py "${args[@]}" 2>&1 | grep -E '^\{|Traceback|Error|NO:' || echo "FALLO $nombre $et"
}

repro() {  # control de reproduccion con main.py (metricas registradas)
  local cfg=$1 out=$2
  [ -f "$out" ] && return
  $PY main.py --config "$cfg" --mode evaluate > "$out" 2>&1
  tr '\r' '\n' < "$out" | grep -E '^\s+(R2|SPAEF|MAE|Bias)\s+:' | sed "s#^#$(basename "$cfg" .yaml) #"
}

{
for s in 42 7 123; do
  r=ec_izas_B_s$s; espera $r; echo "[$(date '+%F %T')] $r"
  repro configs/entre_cuencas/$r.yaml results/entre_cuencas/logs/repro_$r.log
  ev $r $DV val; ev $r $DV val v3; ev $r $IZ val; ev $r $IZ test
done
for s in 42 7 123; do
  r=ec_davos_B_s$s; espera $r; echo "[$(date '+%F %T')] $r"
  repro configs/entre_cuencas/ec_davos_B_valcomotest_s$s.yaml results/entre_cuencas/logs/repro_$r.log
  ev $r $IZ val; ev $r $IZ val v3_davos_1m; ev $r $DV val; ev $r $IZ test
done
for b in izas davos; do
  for s in 42 7 123; do
    r=ec_${b}_esp_B_s$s; espera $r; echo "[$(date '+%F %T')] $r"
    ev $r configs/entre_cuencas/ec_${b}_esp_B_s42.yaml val
  done
done
for b in izas davos; do
  o=$([ $b = izas ] && echo davos || echo izas)
  for s in 42 7 123; do
    r=ec_${b}_rel_s$s; espera $r; echo "[$(date '+%F %T')] $r"
    ev $r configs/entre_cuencas/ec_${o}_B_s42.yaml val
    ev $r configs/entre_cuencas/ec_${b}_B_s42.yaml val
    [ $b = davos ] && ev $r $IZ test
  done
done
for s in 42 7 123; do
  r=ec_conj_s$s; espera $r; echo "[$(date '+%F %T')] $r"
  cm=configs/entre_cuencas/ec_izas_rel_s$s.yaml
  ev $W/$r.pth $IZ val "" $cm; ev $W/$r.pth $DV val "" $cm; ev $W/$r.pth $IZ test "" $cm
done
echo "evaluaciones de redes terminadas"
} >> "$LOG" 2>&1
