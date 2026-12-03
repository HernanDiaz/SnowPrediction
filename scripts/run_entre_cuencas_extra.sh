#!/usr/bin/env bash
# Cola de los analisis EXPLORATORIOS del experimento entre cuencas (registro
# del protocolo del 3-12-2026, 19:00 y 21:10; no deciden H1/H2). Espera a que termine
# la cola principal (scripts/run_entre_cuencas_todo.sh, "cola terminada" en
# cola.out) para no coincidir en memoria ni en GPU, y despues, en serie:
#   1. red B de Izas sin solape y red B de Davos con 1074 teselas (3 semillas
#      cada una; registro del 3-12-2026, 21:10):
#      entrena y evalua (validacion de las dos cuencas, Izas 2025);
#   2. importancia por grupos de canales de las 6 redes B (permutacion;
#      validacion de Izas y de Davos);
#   3. evaluaciones pendientes del peso de la ultima epoca (_last) de las
#      redes B de Izas y de ec_davos_B_s42 (registro del 3-12-2026, 02:10).
# Ningun test de confirmacion se abre. Salta lo ya hecho.
#
#   bash scripts/run_entre_cuencas_extra.sh   (log: results/entre_cuencas/logs/cola_extra.out)
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
LOGE=$OUT/logs/eval_redes.log
MIN_GB=${MIN_GB:-18}
COMMIT=$(git rev-parse --short HEAD)

libre_gb() { powershell -NoProfile -Command '[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)' | tr -d '\r'; }
espera_memoria() {
  local avisado=0
  while [ "$(libre_gb)" -lt "$MIN_GB" ]; do
    [ $avisado = 0 ] && { echo "[$(date '+%F %T')] espera memoria: $(libre_gb) GB libres < $MIN_GB"; avisado=1; }
    sleep 300
  done
}
evalua() {
  espera_memoria
  bash scripts/run_entre_cuencas_eval_redes.sh "$1" >> "$LOGE" 2>&1 \
    || echo "[$(date '+%F %T')] AVISO: evaluaciones de $1 con fallos (ver eval_redes.log)"
}

n0=$(wc -l < $OUT/logs/cola.out)
echo "[$(date '+%F %T')] espera a la cola principal"
until grep -q "cola terminada" $OUT/logs/cola.out; do
  tail -n +$((n0 + 1)) $OUT/logs/cola.out | grep -q "STOP" && { echo "STOP: la cola principal se paro; no se sigue"; exit 1; }
  sleep 600
done
echo "[$(date '+%F %T')] empieza (commit $COMMIT)"

for r in ec_izas_sinsolape_B_s42 ec_izas_sinsolape_B_s7 ec_izas_sinsolape_B_s123 \
         ec_davos_n1074_B_s42 ec_davos_n1074_B_s7 ec_davos_n1074_B_s123; do
  if [ ! -f "$OUT/weights/${r}_last.pth" ]; then
    for intento in 1 2; do
      espera_memoria
      t0=$(date +%s); i=$(date '+%F %T')
      echo "[$i] empieza $r (intento $intento, $(libre_gb) GB libres)"
      "$PY" main.py --config "configs/entre_cuencas/$r.yaml" --mode train > "$OUT/logs/$r.log" 2>&1
      st=$?
      m=$(( ($(date +%s) - t0) / 60 ))
      echo "$r,$i,$(date '+%F %T'),$m,$COMMIT,$st" >> "$OUT/tiempos.csv"
      echo "[$(date '+%F %T')] fin $r: estado $st, $m min"
      [ $st -eq 0 ] && break
      cp "$OUT/logs/$r.log" "$OUT/logs/${r}_fallo$intento.log"
      [ $intento = 2 ] && { echo "STOP: $r fallo dos veces"; exit 1; }
      sleep 600
    done
  fi
  evalua $r
done

for o in izas davos; do for s in 42 7 123; do evalua importancia_ec_${o}_B_s$s; done; done
for r in ec_izas_B_s42 ec_izas_B_s7 ec_izas_B_s123 ec_davos_B_s42; do evalua $r; done
echo "extra terminada"
