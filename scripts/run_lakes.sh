#!/usr/bin/env bash
# Lakes Basin (tercera cuenca, solo inferencia; decision del 11-12-2026).
# Evalua sin reentrenar los mismos modelos que el articulo entre cuencas, en
# tres pasadas (cada tesela se lee una vez por pasada y pasa por todos los
# modelos de la pasada):
#   principal: norma v3_lakes (constantes de la propia cuenca), todos los modelos
#   sensibilidad: norma de la cuenca de origen, redes base y RF
#     (v3 para los de Izas, v3_davos_1m para los de Davos)
# Salta los modelos ya evaluados (resumen.json). Para pararlo: crear
# results/lakes/PARAR (se para antes de la siguiente pasada).
#
#   bash scripts/run_lakes.sh >> results/lakes/logs/lakes.out 2>&1
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/lakes
DAT=configs/lakes/lakes_datos.yaml
FALLOS=0
mkdir -p $OUT/logs

pasada() {  # norma|- modelo...; un reintento con los que falten
  local n=$1; shift
  local et=lakes; [ "$n" != - ] && et=lakes_norma_$n
  for i in 1 2; do
    [ -f "$OUT/PARAR" ] && { echo "[$(date '+%F %T')] PAUSA (existe $OUT/PARAR)"; exit 3; }
    local faltan=()
    for m in "$@"; do local nm=$(basename "${m%%=*}" .pth); [ -f "$OUT/eval/${nm}__${et}/resumen.json" ] || faltan+=("$m"); done
    [ ${#faltan[@]} -eq 0 ] && { echo "[$(date '+%F %T')] $et: todo hecho"; return; }
    echo "[$(date '+%F %T')] $et: ${faltan[*]}"
    $PY scripts/lakes_eval.py --modelo "${faltan[@]}" --datos $DAT \
      $([ "$n" != - ] && echo --norma $n) --guardar-pred $GUARDAR 2>&1 | grep -v Warning | grep -v "teselas, "
  done
  for m in "$@"; do
    m=$(basename "${m%%=*}" .pth)
    [ -f "$OUT/eval/${m}__${et}/resumen.json" ] || { echo "FALLO $m $et"; FALLOS=$((FALLOS + 1)); }
  done
}

# predicciones de 1 m guardadas solo para estos (~1,7 GB cada una; disco)
GUARDAR="canal_izas canal_davos rf_izas rf_davos ec_izas_B_s42 ec_davos_B_s42 ec_izas_rel_s42 ec_davos_rel_s42 ec_conj_s42"

IB="ec_izas_B_s7 ec_izas_B_s42 ec_izas_B_s123"
DB="ec_davos_B_s7 ec_davos_B_s42 ec_davos_B_s123"   # de momento 3 semillas (1, 2, 3 pendientes)
REL="ec_izas_rel_s7 ec_izas_rel_s42 ec_izas_rel_s123 ec_davos_rel_s7 ec_davos_rel_s42 ec_davos_rel_s123"
# la conjunta se carga con la config de la relativa (como en scripts/run_entre_cuencas_confirmacion.sh)
CONJ=$(for s in 7 42 123; do printf "%s " "results/entre_cuencas/weights/ec_conj_s$s.pth=configs/entre_cuencas/ec_izas_rel_s$s.yaml"; done)

pasada - canal_izas canal_davos rf_izas rf_davos $IB $DB $REL $CONJ
pasada v3 rf_izas $IB
pasada v3_davos_1m rf_davos $DB

echo "[$(date '+%F %T')] fin Lakes: $FALLOS fallos"
