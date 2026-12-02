#!/usr/bin/env bash
# Paso 2 del experimento entre cuencas: red relativa de cada cuenca y red
# conjunta, 3 semillas. Espera a que termine la cola del paso 1
# (scripts/run_entre_cuencas.sh, "cola terminada" en logs/cola.out).
# Solo entrenamiento: ningun test se abre. Salta lo ya entrenado.
#
#   bash scripts/run_entre_cuencas_paso2.sh
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
until grep -q "cola terminada" "$OUT/logs/cola.out" 2>/dev/null; do
  grep -q "STOP" "$OUT/logs/cola.out" 2>/dev/null && { echo "STOP: la cola del paso 1 fallo"; exit 1; }
  sleep 300
done
COMMIT=$(git rev-parse --short HEAD)
corre() {   # nombre, comando...
  local r=$1; shift
  if [ -f "$OUT/weights/${r}_last.pth" ]; then echo "salta $r (ya entrenada)"; return 0; fi
  local t0=$(date +%s) i=$(date '+%F %T')
  echo "[$i] empieza $r (commit $COMMIT)"
  "$@" > "$OUT/logs/$r.log" 2>&1
  local st=$? m=$(( ($(date +%s) - t0) / 60 ))
  echo "$r,$i,$(date '+%F %T'),$m,$COMMIT,$st" >> "$OUT/tiempos.csv"
  echo "[$(date '+%F %T')] fin $r: estado $st, $m min"
  [ $st -ne 0 ] && { echo "STOP: $r fallo"; exit 1; }
}
for s in 42 7 123; do corre ec_izas_rel_s$s "$PY" main.py --config configs/entre_cuencas/ec_izas_rel_s$s.yaml --mode train; done
for s in 42 7 123; do corre ec_davos_rel_s$s "$PY" main.py --config configs/entre_cuencas/ec_davos_rel_s$s.yaml --mode train; done
for s in 42 7 123; do corre ec_conj_s$s "$PY" scripts/entre_cuencas_conjunta.py $s; done
echo "paso 2 terminado"
