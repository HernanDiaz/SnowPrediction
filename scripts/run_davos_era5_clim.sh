#!/usr/bin/env bash
# Tras las semillas de la U-Net: (5) Bfac con factor ERA5-Land, reparto por franjas;
# (6) red con climatologia como entrada, diseno de MAPunet.
PY=../../.venv/Scripts/python.exe
while [ ! -f results_davos_mapunet_Ufac_s123.fin ]; do sleep 60; done
N=resunetpp_davos_esp_BfacE5_1m_s42
$PY main.py --config configs/davos_esp/${N}.yaml --mode both > results_davos_${N}.log 2>&1
echo FIN > results_davos_esp_BfacE5.fin
N=resunetpp_davos_mapunet_Bclimfac_1m_s42
if [ ! -f results/davos_1m_mapunet/weights/${N}_last.pth ]; then
  $PY main.py --config configs/davos_mapunet/${N}_A.yaml --mode both > results_davos_${N}_A.log 2>&1
fi
$PY main.py --config configs/davos_mapunet/${N}_B.yaml --mode evaluate > results_davos_${N}_B.log 2>&1
echo FIN > results_davos_mapunet_Bclimfac.fin
