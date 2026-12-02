#!/usr/bin/env bash
# Cola unica del experimento entre cuencas (sustituye desde el 2-12-2026 a
# run_entre_cuencas.sh + run_entre_cuencas_paso2.sh + la cola de evaluacion en
# paralelo, ver registro del protocolo): cada red se entrena y a continuacion
# se evalua (scripts/run_entre_cuencas_eval_redes.sh), en serie, para no
# agotar la memoria virtual. Antes de cada proceso espera a que haya memoria
# comprometida libre suficiente. Solo modo train y evaluaciones permitidas:
# ningun test se abre. Salta lo ya entrenado y lo ya evaluado.
#
#   bash scripts/run_entre_cuencas_todo.sh   (log: results/entre_cuencas/logs/cola.out)
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
LOGE=$OUT/logs/eval_redes.log
MIN_GB=${MIN_GB:-18}
RUNS=(ec_izas_B_s42 ec_izas_B_s7 ec_izas_B_s123
      ec_davos_B_s42 ec_davos_B_s7 ec_davos_B_s123
      ec_izas_esp_B_s42 ec_izas_esp_B_s7 ec_izas_esp_B_s123
      ec_davos_esp_B_s42 ec_davos_esp_B_s7 ec_davos_esp_B_s123
      ec_izas_rel_s42 ec_izas_rel_s7 ec_izas_rel_s123
      ec_davos_rel_s42 ec_davos_rel_s7 ec_davos_rel_s123
      ec_conj_s42 ec_conj_s7 ec_conj_s123)
COMMIT=$(git rev-parse --short HEAD)

libre_gb() { powershell -NoProfile -Command '[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)' | tr -d '\r'; }
espera_memoria() {
  local avisado=0
  while [ "$(libre_gb)" -lt "$MIN_GB" ]; do
    [ $avisado = 0 ] && { echo "[$(date '+%F %T')] espera memoria: $(libre_gb) GB libres < $MIN_GB"; avisado=1; }
    sleep 300
  done
}
entrena() {
  local r=$1
  if [[ $r == ec_conj_* ]]; then "$PY" scripts/entre_cuencas_conjunta.py "${r##*_s}"
  else "$PY" main.py --config "configs/entre_cuencas/$r.yaml" --mode train; fi
}

for r in "${RUNS[@]}"; do
  if [ ! -f "$OUT/weights/${r}_last.pth" ]; then
    for intento in 1 2; do
      espera_memoria
      t0=$(date +%s); i=$(date '+%F %T')
      echo "[$i] empieza $r (commit $COMMIT, intento $intento, $(libre_gb) GB libres)"
      entrena "$r" > "$OUT/logs/$r.log" 2>&1
      st=$?
      m=$(( ($(date +%s) - t0) / 60 ))
      echo "$r,$i,$(date '+%F %T'),$m,$COMMIT,$st" >> "$OUT/tiempos.csv"
      echo "[$(date '+%F %T')] fin $r: estado $st, $m min"
      [ $st -eq 0 ] && break
      cp "$OUT/logs/$r.log" "$OUT/logs/${r}_fallo$intento.log"
      [ $intento = 2 ] && { echo "STOP: $r fallo dos veces"; exit 1; }
      sleep 600
    done
  else
    echo "salta entrenamiento de $r (ya entrenada)"
  fi
  espera_memoria
  bash scripts/run_entre_cuencas_eval_redes.sh "$r" >> "$LOGE" 2>&1 \
    || echo "[$(date '+%F %T')] AVISO: evaluaciones de $r con fallos (ver eval_redes.log)"
done
echo "cola terminada"
