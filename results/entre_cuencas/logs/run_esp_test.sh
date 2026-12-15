P=/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe
for s in 7 42 123; do
  $P scripts/entre_cuencas_eval.py --modelo ec_izas_esp_B_s$s --datos configs/entre_cuencas/ec_izas_esp_B_s42.yaml --split test || echo "FALLO izas $s"
  $P scripts/entre_cuencas_eval.py --modelo ec_davos_esp_B_s$s --datos configs/entre_cuencas/ec_davos_esp_test_datos.yaml --split test || echo "FALLO davos $s"
done
echo FIN
