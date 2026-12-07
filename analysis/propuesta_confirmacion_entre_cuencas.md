# Propuesta (borrador, 7-12-2026): enmienda Izas 2025-26 y congelación de la confirmación

**Actualización 7-12-2026: superado en lo esencial.** Hernán Díaz aprobó
abrir Izas 2025-26 (enmienda 4 del protocolo de 2026, 8.18-8.21) y las
teselas están generadas (registro del 7-12-2026). Siguen abiertas las
decisiones 5 a 7 de la parte B y el procedimiento de congelación.

**Estado original: BORRADOR para Hernán Díaz. No está en ningún protocolo y no se ha
aplicado nada.** Cuando se apruebe, el texto de la parte A pasa como enmienda
fechada a `analysis/protocolo_test_2026.md` (apartado 8) y como registro a
`analysis/protocolo_entre_cuencas.md`, **antes** de generar ninguna tesela de
2025-26. La parte B se registra al congelar.

## A. Enmienda: Izas 2025-26 como test de Davos → Izas

Situación. El protocolo entre cuencas (apartado 8) fija Izas 2025-26 como
test de confirmación de Davos → Izas, y dice que añadir estos modelos a la
evaluación de 2025-26 exige una enmienda al protocolo de 2026, que tiene esa
temporada como su propio test independiente (sin abrir).

Texto propuesto:

> **Enmienda 4 — [fecha] (antes de abrir los datos de 2026).** Motivo: el
> experimento entre cuencas (`analysis/protocolo_entre_cuencas.md`,
> apartado 8) usa la temporada 2025-26 de Izas como test de confirmación de
> Davos → Izas.
>
> 1. *Una sola apertura.* Las teselas de 2025-26 se generan una vez, según
>    el apartado 3 de este protocolo (mismos controles, sin mirar métricas).
>    Con esas teselas se evalúan, en la misma sesión y sin cambiar nada
>    después, los modelos de este protocolo (apartado 4) y los del
>    experimento entre cuencas.
> 2. *Modelos que se añaden* (congelados, mejor época, semillas 7, 42, 123):
>    red B de Davos (`ec_davos_B`), RF y mejor canal de Davos, red relativa
>    de Davos (`ec_davos_rel`), red conjunta (`ec_conj`) y, como referencia
>    dentro de Izas, `ec_izas_B`, `ec_izas_rel` y el RF de Izas. Las
>    entradas de Izas se normalizan con `v3` (y `v3_davos_1m` como
>    sensibilidad), como en desarrollo.
> 3. *Métricas y criterios:* los del protocolo entre cuencas (apartados 7 y
>    9) para esos modelos; los de este protocolo (apartados 5 y 6) para los
>    suyos. Ninguno cambia por la enmienda.
> 4. *Orden:* [elegir] (a) los dos protocolos a la vez; (b) primero los
>    modelos de este protocolo y después los entre cuencas, sin tocar nada en
>    medio.

**Decisiones que son tuyas** (no las tomo yo):

1. ¿Se abre Izas 2025-26 para el entre cuencas? Si no, Davos → Izas se queda
   sin confirmar y el artículo lo declara (solo se confirmaría Izas → Davos
   con el test de Davos).
2. ¿El protocolo de 2026 está listo para evaluarse ya? Su apartado 4 deja
   opcional la red de dos cabezas (enmienda 3 la diseña). Si se abre 2025-26
   ahora, lo que no esté entrenado queda fuera de ese test para siempre.
3. Orden (a) o (b) del punto 4.
4. Las 118 imágenes de cobertura (`Izas_SCF_2025-26.zip`) tienen que
   procesarse a `sat_v2` antes (apartado 3.2); sin ellas no se evalúa.

## B. Congelación de la confirmación

Qué entra (lo mismo que en desarrollo; `scripts/run_entre_cuencas_confirmacion.sh`):

| Dirección | Test | Paso 1 (decide) | Paso 2 (informa) | H3 (informa) |
|---|---|---|---|---|
| Izas → Davos | Davos 2024-2026 | `ec_izas_B` ×3, RF y canal de Izas (+ sensibilidad `v3`) | `ec_izas_rel` ×3, `ec_conj` ×3; nivel de estaciones | `ec_davos_B` ×3, `ec_davos_rel` ×3, RF de Davos |
| Davos → Izas | Izas 2025-26 | `ec_davos_B` ×3, RF y canal de Davos (+ sensibilidad `v3_davos_1m`) | `ec_davos_rel` ×3, `ec_conj` ×3 | `ec_izas_B` ×3, `ec_izas_rel` ×3, RF de Izas |

Decisiones pendientes:

5. **Exploratorios** (`ec_izas_sinsolape_B`, `ec_davos_n1074_B`): DECIDIDO 7-12-2026 (registro del protocolo), fuera. Propuesta original,
   que **no** entren en la confirmación. Son análisis de la asimetría
   decididos después del veredicto de desarrollo; meterlos en el test
   multiplica las lecturas. Se informan solo en validación.
6. **H3 espacial** (`ec_*_esp_B`): no tiene test de confirmación propio
   (su test es otra zona de la misma cuenca); propuesta, se queda en
   validación.
7. **Figuras 5 y 6**: se regeneran con `--split test` sin tocar el código
   (regla del 6-12-2026). Para Izas, `--split test` debe apuntar a 2025-26
   (hoy apunta a 2025): hay que fijarlo antes de congelar.

Procedimiento de congelación (cuando todo lo anterior esté hecho):

1. Commit con todo el código y las configs.
2. Registro fechado en el protocolo entre cuencas con el commit y la lista
   de modelos.
3. Escribir `results/entre_cuencas/CONGELADO.json`:
   `{"commit": "<hash>", "fecha": "...", "registro": "..."}`.
   `scripts/entre_cuencas_eval.py --confirmacion` y
   `scripts/entre_cuencas_nivel_estaciones.py --split test` se niegan a
   leer test si falta, si el commit no es el HEAD o si hay cambios en el
   código.
4. `bash scripts/run_entre_cuencas_confirmacion.sh` una vez
   (`CONF_SOLO=davos` si Izas 2025-26 no se abre). Tiempo estimado: unas
   horas, solo evaluación.
5. Resumen de confirmación, figuras, artículo. No se cambia ningún modelo,
   dato ni criterio después.
