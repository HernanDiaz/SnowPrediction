# Protocolo del experimento entre cuencas (Davos e Izas)

VERSIÓN FINAL del 02-12-2026 (borrador inicial del 30-11-2026), para la
aprobación de Hernán Díaz. Se fija **antes de entrenar o evaluar ningún modelo
de una cuenca sobre la otra**. Queda congelada con el commit que registra la
aprobación; desde entonces no se cambia y cualquier desviación se anota en el
apartado 11 con su motivo y su fecha.

**APROBADO por Hernán Díaz el 02-12-2026.** Congelado desde este commit.

## 1. Pregunta

Lo aprendido hasta ahora, dentro de cada cuenca:

- En terreno ya volado, la climatología (media de vuelos anteriores) con el
  nivel de la fecha no la supera ninguna red (tres intentos en Davos).
- En terreno nunca volado de la misma cuenca, la red supera a Random Forest.
- El nivel de la fecha (cuánta nieve hay en conjunto) no lo da bien la red;
  en Davos lo dan las estaciones.

Queda sin contrastar el caso que justifica una red: **una cuenca en la que no
se ha volado nunca**. La pregunta es si el patrón espacial de la nieve que
aprende una red en una cuenca se transfiere a otra cuenca distinta.

## 2. Hipótesis

- **H1 (principal).** Una red entrenada solo en la cuenca A reproduce el
  patrón espacial de la nieve en la cuenca B mejor que un Random Forest
  entrenado con los mismos datos de A.
- **H2.** Esa red reproduce el patrón en B mejor que el mejor canal de entrada
  tomado solo (sin ningún modelo).
- **H3 (descriptiva).** Cuánto se pierde frente a una red entrenada en la
  propia cuenca B y evaluada en terreno no visto de B.
- **H4 (descriptiva).** Si entrenar con las dos cuencas a la vez cambia el
  resultado en cada una frente a entrenar solo con ella.

Se contrasta en las dos direcciones: Davos → Izas e Izas → Davos.

## 3. Qué se evalúa y qué no

Solo se evalúa el **patrón**, no el nivel. Motivo: en Izas no hay una
referencia fiable del nivel para todos los años. La serie del telenivómetro
de la CHE cubre 25 de 27 vuelos, pero su relación con la media del mapa pasa
de 0,61 (2021) a 1,20 (2025) sin causa conocida (`scripts/izas_nivel_che.py`).
Las conclusiones sobre el nivel a partir de estaciones se limitan a Davos, y
así se dirá en el artículo.

El nivel entra solo como **análisis de sensibilidad** (apartado 7): cuánto
empeoran las métricas absolutas si el nivel de la fecha, en vez de exacto,
tiene un error como el de una estación. No hay criterio sobre él.

## 4. Datos

- **Davos:** `dataset_davos_1m_v1` (1 m, 10 fechas, 2017 a 2026).
  Entrenamiento 2017 a 2021, validación 2022 y 2023, test 2024 a 2026.
- **Izas:** `dataset_v4_ms_sx200` regenerado con los mapas corregidos de marzo
  de 2024 (4926 teselas; protocolo de 2026, apartado 8.9), con los canales de
  satélite v2. Entrenamiento 2021 a 2023, validación 2024, test 2025.
- **Entradas:** los 26 canales de la red B, los mismos índices en las dos
  cuencas (0-4, 6-13, 17-21 y 22-29). Sin climatología: en una cuenca no
  volada no existe.
- **Sx (canales 6-13):** en las dos cuencas, la variante V1 elegida el
  01-12-2026 con el criterio fijado antes de calcularla (apartado "Elección
  del Sx"): método de `maxus`, un acimut, 200 m, MDE de 1 m con decimales,
  mismo código (`data/sx_maxus.py`, `data/patch_sx_maxus.py`). Está en
  `<dataset>/sx_maxus/` y sustituye a los canales 6-13 al cargar
  (`data.sx_dir: sx_maxus`); las teselas originales no se tocan. Sustituye al
  Sx de Jesús en Izas y al de 7 rayos en Davos.
- **Normalización:** cada cuenca con los estadísticos de sus propias
  entradas (`v3` en Izas, `v3_davos_1m` en Davos). Solo usa las entradas, que
  están disponibles sin haber volado. Como análisis de sensibilidad se repite
  la evaluación con los estadísticos de la cuenca de origen.

**Estado (01-12-2026):** la versión regenerada de Izas (4926 teselas, con
`sat_v2`) ya está en la máquina de Hernán y verificada (registro de controles
del 1-12-2026). La temporada 2025-26 recibida en el mismo envío solo se ha
comprobado por huella MD5; no se ha abierto.

## 5. Lo ya visto (para no presentarlo como independiente)

- Validación de Davos (2022 y 2023) y de Izas (2024): usadas muchas veces
  para elegir épocas y variantes dentro de cada cuenca.
- Test de Izas 2025: mirado muchas veces; aquí es solo descriptivo.
- Test de Davos (2024 a 2026) y temporada 2025-26 de Izas: sin abrir.
- Ningún modelo de una cuenca se ha evaluado todavía sobre la otra.
- El 30-11-2026 se consultaron las series de la CHE y de la torre de la
  temporada 2025-26 (días con dato, medias y correlación entre ambas), sin
  abrir ningún mapa de 2026. No ha influido en este diseño. Queda anotado
  porque el protocolo de 2026 dice que esa temporada no se analiza.

## 6. Modelos

Paso 1, la red B de cada cuenca con su configuración ya establecida, cambiando
solo el Sx (V1):

| Dirección | Red | Referencia |
|---|---|---|
| Davos → Izas | Red B de Davos, reparto temporal (configuración de `configs/davos/resunetpp_davos_B_1m_s*.yaml`), mejor época, semillas 7, 42 y 123 | RF de Davos, mismas entradas y mismo entrenamiento |
| Izas → Davos | Red B de Izas (configuración de `results/regen2024`, satélite v2), mejor época, semillas 7, 42 y 123 | RF de Izas, mismas entradas y mismo entrenamiento |

Todos se entrenan de nuevo en la máquina de Hernán con el Sx V1: las 3
semillas de cada red y los dos RF. Los modelos anteriores (red B de Davos,
semilla 42, en `results/davos_1m`; red B de Izas en `results/regen2024`,
cuyos pesos no están aquí) no se usan para la transferencia; solo sirven de
referencia en el control de reproducción (apartado 10). Las configuraciones
nuevas son copias de las anteriores que solo cambian `data.sx_dir` y las
carpetas de salida.

La mejor época se elige con la validación de la cuenca de origen. Ningún dato
de nieve de la cuenca de destino interviene en el entrenamiento ni en la
elección de época.

Paso 2, modelos nuevos de este experimento:

- **Red relativa:** la misma ResUNet++ de B, con objetivo HS dividida por la
  media observada de la fecha, para que aprenda solo el patrón. Una por
  cuenca, 3 semillas.
- **Red conjunta:** la red relativa entrenada con las dos cuencas a la vez,
  3 semillas. La mejor época se elige con la suma de las pérdidas de
  validación de las dos cuencas.

Mismos hiperparámetros que B (50 épocas, sin parada temprana, pérdida con
máscara). No se prueban más variantes.

Referencias sin modelo (H2): correlación por tesela de cada canal de entrada
con la HS observada; se informa el mejor canal, elegido en la cuenca de
origen.

Referencia dentro de la cuenca (H3): en Davos, la red del reparto por
franjas; en Izas, la red B evaluada en su validación temporal y la del
reparto espacial regenerado. Se reentrenan con el Sx V1 y su configuración
ya establecida (3 semillas), para que la comparación con la transferencia no
mezcle dos Sx distintos.

## 7. Métricas

- **Principal: correlación por tesela** (Pearson entre HS observada y
  predicha, píxeles con nieve > 0,01 m y dato válido, teselas con 100 píxeles
  o más), media sin ponderar. No depende del nivel.
- Secundarias: SPAEF por tesela; R² y MAE con el nivel corregido por fecha
  (diagnóstico); las mismas a 5 y 10 m; todo por fecha.
- En Izas, además, sobre la zona común a todos los vuelos, porque la zona
  volada cambia de una fecha a otra (`scripts/izas_media_zona_comun.py`).
- Incertidumbre: por semilla (desviación con n − 1) y por fecha.
- **Sensibilidad al nivel (descriptiva, sin criterio):** R² y MAE con el
  patrón predicho reescalado a un nivel con error, nivel = media observada de
  la fecha × (1 + ε), ε normal de media 0 y desviación σ ∈ {0; 0,1; 0,2;
  0,3; 0,4}, 100 repeticiones por fecha con semilla fija (0). Se calcula en
  las dos cuencas de destino. σ = 0 es la métrica con nivel exacto de la
  línea anterior.

## 8. Dónde se evalúa

- **Desarrollo:** validación de la cuenca de destino (Izas 2024 para
  Davos → Izas; Davos 2022 y 2023 para Izas → Davos). Aquí se leen los pasos
  1 y 2 y se comprueban los criterios.
- **Confirmación, una sola vez y con todo congelado:** test de Davos (2024 a
  2026) para Izas → Davos, e Izas 2025-26 para Davos → Izas. Añadir estos
  modelos a la evaluación de 2025-26 exige una enmienda al protocolo de 2026
  antes de abrir esos datos.
- Izas 2025: se informa como descriptivo.

## 9. Criterios, fijados de antemano

Para cada dirección, en la validación de destino y después en la
confirmación:

1. **H1 cumplida** si la correlación por tesela de la red supera a la del RF
   en las 3 semillas y la diferencia de medias es mayor que 2 veces la
   desviación entre semillas de la red.
2. **H2 cumplida** con el mismo criterio frente al mejor canal solo.
3. H3 y H4 se informan sin criterio.

El experimento se da por positivo solo si H1 se cumple en las dos
direcciones. Si se cumple en una, se informa así. Se publica todo, se cumpla
o no.

## 10. Controles antes de evaluar (sin mirar métricas de transferencia)

- Sx calculado igual en las dos cuencas: hecho. Se recalculó en las dos con
  el mismo código (V1; registro y elección del 01-12-2026).
- Canal a canal: mismas unidades y mismo orden de operaciones; se comparan
  las distribuciones de las entradas (no de la nieve) entre cuencas y se
  anotan los canales que quedan fuera del rango de la cuenca de origen.
  Hecho para las entradas originales (registro del 01-12-2026); se repite
  para los canales Sx V1 antes de entrenar.
- Carga: antes de entrenar, una época de prueba por cuenca para comprobar
  que los canales 6-13 son los de `sx_maxus` y que todo es finito.
- Reproducción: cada red B nueva, evaluada en su propia cuenca, se compara
  con las cifras registradas del modelo anterior (Izas:
  `results/regen2024/resumen_antes_despues.json`; Davos: semilla 42 de
  `results/davos_1m`). Diferencias del orden de la repetición del mismo
  entrenamiento (0,0125 de R² en Izas) se esperan. Si la media de R² cae más
  de 0,05, se para y se revisa la carga antes de cualquier evaluación de
  transferencia. Se informa la diferencia, sea cual sea.
- Ningún píxel sin dato llega a las métricas.

## 11. Desviaciones

**02-12-2026, antes de entrenar. Precisión del "reparto espacial regenerado"
de Izas (referencia H3).** El reparto espacial del primer artículo asigna las
franjas por el nombre de la tesela, que es relativo al recorte de cada vuelo
(orígenes desplazados hasta 914 px, commit d5dcb21): 497 de las 883 teselas
de validación y 28 de las 720 de test cubren terreno que el entrenamiento ve
en otras fechas, y su CSV es de la versión de 4892 teselas. Se rehace con las
mismas fronteras (columnas 768 y 1280, mismo margen) sobre la posición real
(`data/tile_georef.csv`): `data/make_spatial_split_real.py` →
`dataset_v4_ms_sx200_spatial_real.csv`. Entrenamiento 3070 teselas,
validación 632, test 446, margen 778; ningún solape en terreno entre
conjuntos (comprobado). Normalización `v3_spatial` sin cambios (MDE 1945 /
106 m; el entrenamiento del reparto nuevo da 1953 / 111 m). Decidido por
Hernán Díaz sin haber visto ninguna métrica.

**02-12-2026, antes de entrenar. Concreción de cálculos que el texto deja
abiertos** (fijada por Claude por delegación de Hernán Díaz, sin ningún
resultado entrenado):

1. *Qué red decide.* Los criterios del apartado 9 (H1, H2 y el veredicto
   positivo) se aplican a la red B del paso 1. Las redes del paso 2 (relativa
   y conjunta) se evalúan con los mismos cálculos y se informan, pero no
   cambian el veredicto. Así no se elige a posteriori la mejor de varias.
2. *Media de la fecha (red relativa).* Media de la HS observada (negativas a
   0) sobre los píxeles con dato de todas las teselas de esa fecha en el
   dataset de origen; solo fechas de entrenamiento y validación (no se lee
   ninguna máscara de test de Davos).
3. *Píxeles de las métricas.* Correlación y SPAEF por tesela: píxeles con
   dato y HS observada > 0,01 m, teselas con 100 o más. R² y MAE: los mismos
   píxeles, por fecha y en conjunto, con la predicción (negativas a 0)
   reescalada por fecha para que su media sobre esos píxeles sea la media
   observada (σ = 0) o la media con error (sensibilidad).
4. *5 y 10 m.* Medias por bloques de 5 × 5 y 10 × 10 píxeles con al menos la
   mitad con dato; correlación por tesela en los bloques con HS observada
   media > 0,01 m, teselas con 10 bloques o más.
5. *Mejor canal (H2).* De los 26 canales de entrada normalizados y con signo
   (+ o −), el de mayor correlación media por tesela en las teselas de
   entrenamiento de la cuenca de origen; se aplica tal cual en destino.
6. *Red conjunta.* Entrenamiento con la unión de los dos conjuntos de
   entrenamiento, cada cuenca con su normalización; mejor época = mínima
   suma de las dos pérdidas de validación (cada una, media de sus lotes).
7. *Zona común de Izas.* Píxeles de la malla del MDE con dato LiDAR en los 27
   vuelos de 2021 a 2025 según las máscaras de las teselas (solo huella, no
   valores).
8. *Sensibilidad a la normalización.* Las entradas de destino normalizadas
   con las constantes de la cuenca de origen.
9. *Control de reproducción en Davos.* Sin abrir el test: la red B nueva se
   evalúa en la validación (`dataset_davos_1m_v1_sub_valcomotest.csv`, solo
   2022 y 2023) y se compara con la evaluación registrada del modelo anterior
   en esa misma validación (R² −0,098, SPAEF 0,606, semilla 42). En Izas, con
   el test de 2025 (descriptivo) frente a `results/regen2024` (R² 0,231 de
   media).

## Registro de controles — 1-12-2026 (sin GPU, sin métricas de transferencia)

**Datos.** Envío de Moisés del 1-12-2026 incorporado a `dataset_v4_ms_sx200`
(4926 teselas). Huellas: 14 ficheros y 15 054 teselas, todas coinciden. Los
10 mapas (marzo de 2024 y 2025-26) coinciden con las huellas del protocolo de
2026. Las 138 teselas de marzo de 2024 reproducen el MDE en su posición
(diferencia 0) y sus máscaras salen de los mapas corregidos (5·10⁻⁷ m).
`sat_v2` (478 teselas) y `clim_v1` (500) regenerados aquí con el código del
repositorio: idénticos bit a bit. Teselas antiguas en
`_reemplazadas_mapas2024/`. De 2025-26 solo se calcularon huellas.

**Lectura desde la rama `davos-prep`.** Uniones (junctions) a `images`,
`masks`, `sat_v2` y `clim_v1` de Izas; las dos cuencas cargan con el código de
entrenamiento, 26 canales, valores finitos, normalizados en [−3, 3].

**Sx (no superado).** Los rásteres de Izas (calculados por Jesús) no se
reproducen con la fórmula de Davos (`data/davos/sx.py`). Ventana de 700 × 700
px con 250-320 m de margen, acimut 0 y 270:
- 1 m, 1 rayo, paso 1 m: correlación 0,89 / 0,93, sesgo −1,5°.
- 1 m, 7 rayos en 30°, paso 2 m (Davos): 0,90 / 0,93, sesgo −2,2°.
- MDE de 5 m de Jesús (`izas5mextint.asc`, enteros) llevado a 1 m: 0,90 / 0,92.
- Convenio de acimut correcto (0 = norte); 200 m es la distancia con mayor
  correlación; desplazamiento óptimo de 2 px (correlación 0,91 / 0,94).
- En la muestra de entrenamiento, el p99 del Sx de Davos es 52-60° y el de
  Izas 35-47°, con valores cuantizados (35,26°, 36,87°, 45°); entre el 6 y el
  22 % de los píxeles de Davos quedan fuera del rango de Izas según la
  dirección.

**Distribuciones de las entradas** (`analysis/entre_cuencas_canales.csv`,
250 teselas de entrenamiento por cuenca):
- Elevación absoluta: el 65 % de los píxeles de Davos queda fuera del rango
  de Izas. Con la normalización de cada cuenca pasa a ser elevación relativa
  dentro de la cuenca; se declara.
- Persistencia de 30 y 60 días: en Davos casi siempre 1 (vuelos en el pico de
  acumulación); en Izas cubre todo el rango. Diferencia real entre cuencas; se
  declara.
- TPI de 5 m de Izas: un 3,9 % de píxeles con artefactos (hasta ±10 000 m),
  ya tratados como sin dato por la normalización v3.
- Pendiente, orientación y TPI de 1 m: menos del 6 % fuera de rango.

## Elección del Sx — criterio fijado el 01-12-2026, antes de calcularlo

Motivo: el Sx de Izas (rásteres de Jesús) no se reproduce exactamente y hay
que calcular el mismo índice en las dos cuencas. No hay un Sx "verdadero";
se elige la variante que más explica la distribución de la nieve, usando
**solo las temporadas de entrenamiento de cada cuenca** (Izas 2021-2023,
Davos 2017-2021). Ninguna validación ni test interviene.

**Variantes** (8 acimuts, 200 m, idéntico código en las dos cuencas):
- V1: un acimut, celda a celda, MDE de 1 m con decimales
  (`data/sx_maxus.py`, `entero=False`). Es la de `maxus` sin redondeo.
- V2: media de 7 rayos en un sector de 30°, paso de 2 m, interpolación
  bilineal (`data/davos/sx.py`), MDE de 1 m. Es la del dataset de Davos.
- V3: como V1, sobre el MDE agregado a 5 m (media de 5 × 5 píxeles), llevado
  a 1 m por interpolación bilineal.
- V0 (solo Izas, descriptiva, no elegible): rásteres de Jesús.

**Datos.** Muestra fija (semilla 0) de 600 teselas de entrenamiento por
cuenca y hasta 1000 píxeles con dato por tesela. Objetivo: HS relativa a la
media de su fecha (HS / media de la fecha en la muestra), para medir el
patrón y no el nivel; se excluyen las fechas con media < 0,05 m. HS negativa
a 0. Se excluyen píxeles con TPI de 5 m mayor de 100 m en valor absoluto
(artefactos).

**Modelo.** Random Forest (100 árboles, profundidad 14, hoja mínima 20,
semilla 0). Base: los 10 canales de terreno sin Sx (MDE, pendiente,
northness, eastness y TPI a 1 m y a 5 m). Con Sx: la base más los 8 canales
de la variante.

**Validación cruzada espacial.** 4 franjas por columna (este-oeste) con el
mismo número de teselas; se entrena con 3 y se evalúa en la cuarta. Mide lo
que importa en el experimento: lugares no vistos.

**Métrica.** Ganancia de R² de cada variante = R²(base + Sx) − R²(base), en
la franja evaluada, media de las 4 franjas.

**Regla de decisión.**
1. Se elige la variante con mayor ganancia media, promediando las dos
   cuencas con el mismo peso.
2. Si la ventaja de la ganadora sobre V1 es menor que 0,005 de R², o no se
   da en las dos cuencas, se mantiene V1 (la más cercana al índice usado en
   el primer artículo).
3. El resultado se registra aquí tal cual, sea cual sea.

**Resultado (01-12-2026, aplicado sin cambios al criterio).** Salidas en
`analysis/sx_eleccion/` (`resultado_izas.json`, `resultado_davos.json`,
`decision.json`; script `scripts/sx_eleccion.py`).

| | Izas | Davos | Media de las dos |
|---|---|---|---|
| Píxeles / fechas | 599 998 / 15 | 600 000 / 5 | |
| R² de la base (media de franjas) | 0,086 | 0,385 | |
| Ganancia V1 | 0,112 | 0,018 | **0,065** |
| Ganancia V2 | 0,108 | 0,017 | 0,063 |
| Ganancia V3 | 0,102 | 0,006 | 0,054 |
| Ganancia V0 (descriptiva) | 0,100 | — | |

**Elegida: V1.** Es la de mayor ganancia en las dos cuencas, así que la regla
no llega al paso 2. Es la versión ya calculada para los dos conjuntos
(`sx_maxus/`, se carga con `data.sx_dir: sx_maxus`).

Observaciones, sin consecuencias para la elección: la diferencia entre V1 y V2
es pequeña; la agregación a 5 m es la que menos aporta, sobre todo en Davos;
en Izas V1 explica algo más que los rásteres de Jesús (V0). El Sx aporta mucho
más en Izas que en Davos, donde el resto del terreno ya explica más (R² de la
base 0,39 frente a 0,09) y todos los vuelos son del pico de acumulación. Se
tendrá en cuenta al interpretar la transferencia.

## Registro de controles — 2-12-2026 (antes de entrenar, sin métricas de transferencia)

- **Distribución del Sx V1** (`scripts/entre_cuencas_canales_sx.py` →
  `analysis/entre_cuencas_canales_sx.csv`, 250 teselas de entrenamiento por
  cuenca): p99 en Izas 33-46°, en Davos 55-62°. Fuera del rango [p1, p99] de
  Izas queda entre el 8 y el 29 % de los píxeles de Davos según la dirección
  (con el Sx anterior, 6-22 %); de Izas fuera del de Davos, menos del 0,5 %.
  Diferencia real de relieve; se declara.
- **Carga** (`scripts/entre_cuencas_control_carga.py`, 40 teselas de
  entrenamiento y 40 de validación por configuración): en `ec_izas_B`,
  `ec_davos_B`, `ec_davos_esp_B` y `ec_izas_esp_B` los canales 6-13 de la
  entrada son exactamente `sx_maxus`/90 (diferencia 0), todo finito, y el
  resto de canales idéntico a la carga sin `sx_dir`.
- **Época de prueba** (semilla 42, solo entrenamiento, salidas fuera del
  repositorio): Izas 4241 / 465 teselas, pérdida 0,243 / 0,606, 7 min por
  época; Davos 12 396 / 1830 teselas, 0,611 / 0,611, 11 min por época
  (RTX 5060 Ti). Ningún test abierto.
- **Configuraciones** (`scripts/generate_entre_cuencas_configs.py` →
  `configs/entre_cuencas/`): copias de las de origen; solo cambian
  `sx_dir`, la semilla, las salidas y, en `ec_izas_esp_B`, el reparto
  (apartado 11). Comprobado con diff.
- **RF** (`scripts/entre_cuencas_rf.py`): hiperparámetros fijados antes de
  entrenar (los del RF v6 de Izas, 150 píxeles por tesela, semilla 42),
  mismas entradas normalizadas que la red.

## Registro — 2-12-2026, referencias sin red y cola de evaluación (antes de ninguna red)

- **Mejor canal** (`scripts/entre_cuencas_mejor_canal.py`): en las dos cuencas
  el TPI de 1 m con signo − (r medio en entrenamiento 0,475 en Izas, 0,562 en
  Davos). Al ser el mismo canal y la correlación invariante a la
  normalización, su resultado en destino no cambia con la norma de origen.
- **Referencias en validación** (`scripts/run_entre_cuencas_eval_ref.sh`,
  correlación por tesela): Davos→Izas RF 0,415, canal 0,391; Izas→Davos RF
  0,503, canal 0,500. Propia cuenca: RF Izas 0,504, RF Davos 0,577. Con la
  norma de origen: RF Davos→Izas 0,380, RF Izas→Davos 0,482. Izas 2025
  (descriptivo): RF Davos 0,573, canal 0,522. Son los umbrales de H1 y H2.
- **Control de reproducción de Davos**: `configs/entre_cuencas/
  ec_davos_B_valcomotest_s{7,42,123}.yaml` = `ec_davos_B` con el csv
  `valcomotest` (validación 2022-23 como test) y salidas propias.
- **Cola de evaluación** (`scripts/run_entre_cuencas_eval_redes.sh`): espera
  a que acabe cada red y la evalúa con el peso best-val. Para las redes
  relativa y conjunta no se reescala la salida: correlación, SPAEF y nivel
  corregido por fecha son invariantes a multiplicar por una constante
  positiva por fecha. La conjunta se carga con la arquitectura de
  `ec_izas_rel` (idéntica en las dos cuencas, comprobado en el script).

## Registro — 2-12-2026, 17:30: incidencia de memoria y cola única (sin cambio de protocolo)

- **Incidencia.** El primer intento de `ec_davos_B_s42` cayó al final de la
  época 1 (WinError 1455, memoria virtual agotada al lanzar los procesos de
  carga de validación) mientras corrían a la vez evaluaciones de
  `ec_izas_B_s123`. Causa: el archivo de paginación lo gestiona Windows en
  C:, que tiene 5,7 GB libres, así que el límite de memoria comprometida queda
  en ~52 GB, de los que otros programas ocupan ~30. Log conservado
  (`logs/ec_davos_B_s42_fallo0.log`); la red se reentrena desde cero con la
  misma semilla. Ningún resultado se vio ni se descartó por esta causa.
- **Cambios operativos, sin efecto en los resultados.** (1) Cola única
  `scripts/run_entre_cuencas_todo.sh`: cada red se entrena y se evalúa en
  serie (nunca a la vez), con espera a tener ≥ 18 GB de memoria comprometida
  libre y un reintento. (2) Las redes de Davos (y la conjunta) usan 2 procesos
  de carga en vez de 4: sin aumentación los datos de cada tesela son
  deterministas y el barajado lo hace el proceso principal, así que los lotes
  son los mismos. (3) Corregido un fallo latente de
  `entre_cuencas_conjunta.py`: exigía `training` idéntico en las dos cuencas
  y difería solo en `num_workers` (0 en Izas, 4 en Davos); ahora se compara
  sin ese campo (comprobado: modelo y entrenamiento iguales en las 3
  semillas).
- **Control de reproducción de Izas (3 semillas, test 2025, best-val).** R²
  0,1831 / 0,1836 / 0,1965 (semillas 42 / 7 / 123), media 0,188 frente a
  0,231 registrada: descenso 0,043, por debajo del umbral de 0,05. Por
  semilla, 42 y 123 quedan cerca de lo registrado (0,161, 0,241) y la 7 baja
  (0,291 → 0,184); las tres nuevas son muy parecidas entre sí. Se da por
  superado y se declara el descenso (incluye el cambio de Sx a V1).

## Registro — 3-12-2026, 02:10: control de reproducción de Davos y sensibilidad a la época (antes de verla)

- **Cola antigua de evaluación.** Un proceso hijo de la cola de evaluación
  paralela (`run_entre_cuencas_eval_redes.sh` antiguo) siguió vivo tras
  pararla y evaluó `ec_davos_B_s42` a la vez que la cola única; parado. La
  evaluación duplicada en Davos dio cifras idénticas (cálculo determinista).
- **Control de reproducción de Davos (semilla 42, validación 2022-23).** R²
  −0,078 frente a −0,098 registrado: superado según el criterio (R²). Pero la
  correlación por tesela baja de 0,737 (red anterior) a 0,643 y el SPAEF de
  0,606 a 0,492. Comprobado que no es la carga: el Sx V1 de Davos correlaciona
  0,97-0,99 con el anterior en los 8 azimuts (0,01 traspuesto; 30 teselas).
  Causa: la selección de época. La pérdida de validación de Davos oscila
  mucho (0,62 / 0,80 / 0,63 / 0,50 / 0,61 en las épocas 1-5) y el mínimo de
  la red nueva cae en la época 4 (0,501), el de la anterior en la 46 (0,492).
  En Izas los mínimos caen en las épocas 4, 7 y 6.
- **Sensibilidad a la época (declarada ahora, antes de verla; no decide).**
  Para las 6 redes B se evalúa además el peso de la última época (`_last`) en
  la validación de destino y en la propia. Se informa junto al best-val; el
  criterio H1/H2 sigue aplicándose solo al best-val (apartado 11).

## Registro — 3-12-2026, 18:00: análisis descriptivo «patrón transferido × nivel de estaciones» (antes de verlo)

Pedido por Hernán Díaz. Se fija antes de evaluar ninguna red relativa y antes
de abrir el test de Davos. **Descriptivo: no cambia H1, H2 ni el veredicto.**
Pregunta: en una cuenca sin vuelos LiDAR pero con estaciones, qué mapa de
espesor en metros se obtiene con el patrón aprendido en otra cuenca.

- **Dirección:** solo Izas → Davos (en Izas no hay un nivel de estaciones
  fiable para todas las fechas, apartado 3).
- **Nivel de cada fecha, tres variantes, mismo cálculo:**
  1. *Estaciones (principal, sin ningún vuelo de Davos):* media de la HS de
     las 9 estaciones IMIS de los experimentos anteriores (DAV2, DAV3, DAV4,
     FLU2, KES2, KLO3, PAR2, WFJ2, ZNZ2; `data/davos/proc_imis/hs_en_vuelos.csv`,
     cm → m), ignorando las que falten ese día.
  2. *Factor de estaciones × nivel histórico (como los experimentos anteriores
     de Davos):* `dataset_davos_1m_v1/factor_imis.csv` × media de la HS
     observada de Davos en sus fechas de entrenamiento (2017-2021; misma
     media de fecha que la red relativa, decisión 2). Supone vuelos pasados.
  3. *Observado (oráculo):* media de la HS observada de la fecha.
- **Mapa en metros:** predicción (negativas a 0) reescalada por fecha para que
  su media sobre los píxeles con dato de esa fecha (solo huella, sin valores
  de nieve) sea el nivel. Mismo cálculo para todos los modelos.
- **Modelos:** transferidos de Izas: red relativa (`ec_izas_rel`), red B
  (`ec_izas_B`), red conjunta (`ec_conj`), 3 semillas, best-val; RF de Izas.
  Techo dentro de Davos: `ec_davos_rel` y `ec_davos_B`. Suelo: mapa plano
  (el nivel en todos los píxeles).
- **Métricas:** R², MAE y sesgo en metros sobre los píxeles de la decisión 3
  (dato y HS observada > 0,01 m), por fecha y en conjunto; media y
  desviación entre semillas (n − 1).
- **Dónde:** validación de Davos (2022-2023, `_sub`) en desarrollo; test de
  Davos (2024-2026) solo en la confirmación, con todo congelado y una sola
  vez, como el resto.
- No se prueban otras formas de calcular el nivel ni otras estaciones.

## Registro — 3-12-2026, 18:10: veredicto de desarrollo (paso 1, redes B, best-val)

`scripts/entre_cuencas_resumen.py` → `results/entre_cuencas/resumen_desarrollo.json`.
Validación de destino, correlación por tesela, semillas 7 / 42 / 123:

| Dirección | Red B | Media ± sd | RF | Mejor canal | H1 | H2 |
|---|---|---|---|---|---|---|
| Davos → Izas | 0,450 / 0,473 / 0,473 | 0,465 ± 0,013 | 0,415 | 0,391 | **cumplida** (+0,050 > 0,026) | **cumplida** (+0,074) |
| Izas → Davos | 0,491 / 0,489 / 0,499 | 0,493 ± 0,005 | 0,503 | 0,500 | no (−0,010; ninguna semilla supera) | no (−0,008) |

**Veredicto de desarrollo: «en una dirección»** (Davos → Izas). Falta la
confirmación en los test, una sola vez y con todo congelado (apartado 8).

Secundarias y descriptivas (no deciden):
- SPAEF por tesela: la red supera al RF en las dos direcciones (Davos → Izas
  0,190 ± 0,009 frente a 0,151; Izas → Davos 0,370 ± 0,003 frente a 0,312).
- R² con nivel corregido: el RF supera a la red en las dos (Davos → Izas
  0,172 ± 0,040 frente a 0,228; Izas → Davos 0,230 ± 0,010 frente a 0,310).
  Discrepancia entre métricas a tratar en la discusión.
- Normalización de origen: baja todo; Davos → Izas red 0,440 ± 0,015, RF
  0,380; Izas → Davos red 0,435 ± 0,004, RF 0,482.
- Zona común de Izas: red 0,550 ± 0,017, RF 0,448.
- Izas 2025 (descriptivo): red de Davos 0,570 ± 0,017, RF de Davos 0,573.
- Propia cuenca (H3): red B Izas 0,600 ± 0,004 (RF 0,504); red B Davos
  0,687 ± 0,039 (RF 0,577).
- Control de reproducción de Davos, semilla 123 (validación 2022-23): R²
  0,010, SPAEF 0,586; superado.
- Sensibilidad a la época (`_last`, semillas 7 y 123 de Davos): Davos → Izas
  0,447 y 0,455 (best-val 0,450 y 0,473); propia 0,742 y 0,736. Faltan las
  evaluaciones `_last` de las redes de Izas y de Davos s42 (se harán con la
  GPU libre).

## Registro — 3-12-2026, 19:00: análisis exploratorios de la asimetría (después del veredicto de desarrollo)

Pedidos por Hernán Díaz. **Exploratorios: se deciden después de ver el
veredicto de desarrollo (registro de las 18:10), no deciden H1, H2 ni el
veredicto, y se informarán como no registrados de antemano.** Se fijan ahora,
antes de calcularlos, y no se prueban variantes. Ninguno abre un test de
confirmación. Se ejecutan al terminar la cola principal
(`scripts/run_entre_cuencas_extra.sh`, log `logs/cola_extra.out`).

1. **Tamaño frente a cuenca.** Red B de Davos entrenada con 4241 teselas, las
   mismas que Izas (`scripts/entre_cuencas_davos_n4241.py`): posiciones del
   entrenamiento de Davos en orden aleatorio (semilla 0) con todas sus
   fechas, hasta 4241 teselas (1506 de 4439 posiciones; reparto por fecha
   proporcional al completo). Validación, test, normalización e
   hiperparámetros sin cambios; 3 semillas, best-val
   (`ec_davos_n4241_B_s{7,42,123}`). Se evalúa en la validación de Izas
   (transferencia), la de Davos (propia) e Izas 2025 (descriptivo).
   Lectura: si con 4241 teselas Davos → Izas sigue por encima del RF de
   Davos (0,415), la asimetría no se explica solo por el tamaño. Limitación:
   en Izas las teselas de entrenamiento solapan un 50 % y en Davos no, así
   que a igual número de teselas Davos cubre más terreno distinto.
2. **Importancia por grupos de canales** (`entre_cuencas_eval.py --permuta`).
   Para cada red B (6) y en la validación de las dos cuencas, los canales
   de un grupo se sustituyen por los de otra tesela del mismo conjunto
   (permutación fija, semilla 0, una repetición). Grupos: terreno 1 m
   (0-4), Sx (6-13), terreno 5 m (17-21), satélite nieve (22, 24-26),
   satélite nubes (23, 27-29). Importancia = caída de la correlación por
   tesela frente a la evaluación sin permutar; media y sd entre semillas.
   Pregunta: si la red de Izas se apoya más en el satélite y la de Davos en
   el terreno, y si eso cambia entre la cuenca propia y la de destino.
   Comprobación hecha (mejor canal de Davos, TPI 1 m, en la validación de
   Izas): permutando terreno 1 m la correlación cae de 0,391 a 0,002;
   permutando Sx queda igual (0,391).
3. Además, en esa cola, las evaluaciones `_last` pendientes (registro del
   3-12-2026, 02:10).

## Registro — 3-12-2026, 21:10: regla de teselas distinta entre cuencas (solape) — sensibilidad y cambio del análisis de tamaño

Señalado por Hernán Díaz. **Diferencia de protocolo no declarada hasta
ahora:** en el entrenamiento de Izas las teselas van con paso 128 (solape del
50 %: 4241 teselas, de ellas 1074 en la rejilla de 256), y en Davos sin solape
(12 396). Validación y test van sin solape en las dos cuencas, así que las
métricas se calculan igual; la diferencia está solo en cómo se recorta el
entrenamiento. Afecta a las redes B del paso 1 (y a las del paso 2).

- **El veredicto registrado no cambia.** Deciden las redes B tal como se
  registraron; cambiarlas después de ver el veredicto sería elegir a
  posteriori. La diferencia se declara en el artículo.
- **Sensibilidad (fijada ahora, antes de calcularla):** red B de Izas con la
  regla de Davos, solo las 1074 teselas de entrenamiento de la rejilla de 256
  (`scripts/entre_cuencas_izas_sinsolape.py`, `ec_izas_sinsolape_B_s{7,42,123}`;
  cubren el 87 % de los píxeles × fecha del entrenamiento completo; el resto
  solo lo alcanzan teselas desplazadas). Todo lo demás igual. Se evalúa en
  la validación de Davos (transferencia), la de Izas e Izas 2025, se le
  aplican los cálculos de H1 y H2 y se informa junto al registrado. En la
  confirmación se evalúa también, una sola vez, como sensibilidad. Si
  difiere del registrado se informan los dos; el veredicto es el registrado.
- **El análisis de tamaño del registro de las 19:00 se sustituye antes de
  ejecutarse** (no se llegó a entrenar): con solape en Izas, igualar el número
  de teselas no iguala la información. Pasa a ser la red B de Davos con 1074
  teselas sin solape (`scripts/entre_cuencas_davos_n1074.py`,
  `ec_davos_n1074_B_s{7,42,123}`; mismo procedimiento: posiciones al azar,
  semilla 0, todas sus fechas, recorte a 1074; 389 de 4439 posiciones).
  Así `ec_davos_n1074_B` e `ec_izas_sinsolape_B` tienen la misma regla y el
  mismo número de píxeles × fecha de entrenamiento (1074 × 256²), y la
  comparación Davos → Izas frente a Izas → Davos queda simétrica en tamaño.
  Lectura: si con 1074 teselas Davos → Izas sigue por encima del RF de Davos
  (0,415) e Izas → Davos sigue por debajo del RF de Izas (0,503), la
  asimetría no se explica por el tamaño.
- La importancia por grupos de canales no cambia (redes B registradas).
- Orden en `scripts/run_entre_cuencas_extra.sh`: Izas sin solape, Davos 1074,
  importancia, evaluaciones `_last`. Coste estimado ~20 h.

## Registro — 4-12-2026, 09:30: resultados de la red B de Izas con partición espacial (H3, descriptivo)

Bloque `ec_izas_esp_B_s{42,7,123}` terminado (entrenamiento 291/240/239 min;
evaluación en la validación espacial de Izas, 632 teselas, sin fallos). No
decide H1/H2; es la referencia de cuenca propia con partición espacial.

| Semilla | r por tesela | SPAEF | R² nivel | MAE nivel (m) |
|---|---|---|---|---|
| 42 | 0,659 | 0,480 | 0,267 | 0,419 |
| 7 | 0,638 | 0,494 | 0,264 | 0,422 |
| 123 | 0,617 | 0,437 | 0,285 | 0,444 |
| media ± sd | 0,638 ± 0,021 | 0,470 | 0,272 | 0,428 |

Para comparar (no es la misma validación): la red B de Izas con partición
temporal da 0,600 ± 0,004 en la validación temporal (2024). La partición
espacial (ubicaciones nuevas, años vistos) es más fácil que la temporal, igual
que en el estudio anterior de Izas. Siguen las redes espaciales de Davos.

## Registro — 4-12-2026, 22:45: parada manual de la cola y sensibilidad a la época (`_last`) completa

**Parada.** A las 19:36 se paró la cola a mano (Hernán necesitaba la GPU).
`ec_davos_esp_B_s123` iba por la época ~10; su log se guarda como
`logs/ec_davos_esp_B_s123_interrumpida.log` y se reentrena desde cero (misma
semilla y configuración). Reanudada a las 22:27 (commit 2f403ed; el código
de entrenamiento no ha cambiado desde 5d56773). Al reanudar, la cola hizo las
evaluaciones `_last` pendientes de las redes B (previstas en la cola extra; la
cola extra las saltará).

**Sensibilidad a la época (registro del 3-12-2026, 02:10; no decide).**
Correlación por tesela, validación; peso best-val frente a peso de la última
época (50):

| | best-val (7/42/123) | `_last` (7/42/123) | `_last` media ± sd |
|---|---|---|---|
| Davos → Izas (destino) | 0,450 / 0,473 / 0,473 | 0,447 / 0,443 / 0,455 | 0,448 ± 0,006 |
| Davos propia | 0,687 (media) | 0,742 / 0,741 / 0,736 | 0,740 ± 0,003 |
| Izas → Davos (destino) | 0,491 / 0,489 / 0,499 | 0,488 / 0,483 / 0,492 | 0,488 ± 0,004 |
| Izas propia | 0,600 (media) | 0,619 / 0,620 / 0,635 | 0,625 ± 0,009 |

Lectura: entrenar hasta el final mejora la cuenca propia y empeora un poco la
transferencia (sobreajuste a la cuenca de origen). Con `_last` el criterio
daría lo mismo: Davos → Izas 0,448 frente al RF 0,415 (supera en 3 semillas,
diferencia 0,033 > 2·sd 0,012); Izas → Davos 0,488 frente al RF 0,503 (no).
El veredicto registrado (best-val) no cambia.

## Registro — 5-12-2026, 03:35: resultados de la red B de Davos con partición espacial (H3, descriptivo)

Bloque `ec_davos_esp_B_s{42,7,123}` terminado (280/276/283 min; la s123 es el
reentrenamiento completo tras la parada manual del 4-12). Evaluación en la
validación de franjas de Davos (963 teselas), sin fallos. No decide H1/H2.

| Semilla | r por tesela | SPAEF | R² nivel | MAE nivel (m) |
|---|---|---|---|---|
| 42 | 0,603 | 0,499 | 0,388 | 0,311 |
| 7 | 0,614 | 0,495 | 0,405 | 0,304 |
| 123 | 0,601 | 0,476 | 0,398 | 0,307 |
| media ± sd | 0,606 ± 0,007 | 0,490 | 0,397 | 0,307 |

Para comparar (validaciones distintas): red B de Davos con partición temporal,
0,687 en su validación temporal (2022-23). Al revés que en Izas (espacial
0,638 > temporal 0,600), en Davos la partición espacial es más difícil que la
temporal. Una explicación posible, sin contrastar: Davos cubre más
superficie con un terreno más variado entre franjas, de modo que las
ubicaciones nuevas pesan más que los años nuevos; en Izas el año de
validación (2024) es el difícil.
Referencia para la transferencia: Izas → Davos (0,493) queda a 0,11 de la red
espacial propia de Davos; Davos → Izas (0,465) a 0,17 de la espacial de Izas.
Sigue el paso 2 (redes relativas y conjunta).

## Registro — 5-12-2026, 19:30: resultados de la red relativa de Izas (paso 2, no decide)

Bloque `ec_izas_rel_s{42,7,123}` terminado (308/314/319 min), evaluado con el
peso best-val sin fallos (`results/entre_cuencas/eval/ec_izas_rel_*`). Según
la decisión 1 del protocolo, las redes del paso 2 se informan pero no cambian
el veredicto. Correlación media por tesela, validación:

| | s7 | s42 | s123 | media ± sd | red B | RF |
|---|---|---|---|---|---|---|
| Izas → Davos (destino) | 0,492 | 0,497 | 0,492 | 0,493 ± 0,003 | 0,493 ± 0,005 | 0,503 |
| Izas propia (2024) | 0,596 | 0,630 | 0,631 | 0,619 ± 0,020 | 0,600 ± 0,004 | 0,504 |

Secundarias en Davos (red relativa / red B): SPAEF 0,369 / 0,370; r a 5 m
0,510 / 0,512; R² nivel 0,209 / 0,230; MAE nivel 0,433 / 0,428 m. Izas 2025
(descriptivo): 0,638 ± 0,022 (red B 0,619).

Lectura: quitar el nivel del objetivo no cambia la transferencia Izas →
Davos; las tres semillas siguen por debajo del RF. En la cuenca propia sube
algo la correlación con más dispersión entre semillas, y bajan SPAEF y R²
nivel en la validación de Izas (0,077 frente a 0,129 y −0,75 frente a
−0,41; en esa validación ya eran bajos con la red B). Sigue `ec_davos_rel`
(empezó 19:17).

## Registro — 6-12-2026: figura de mapas de predicción (regla fija antes del test)

Figura `paper_entre_cuencas/figscripts/fig05_prediction_maps.py`, hecha y
revisada solo con validación (`--split val`). Para la confirmación se
regenera con `--split test` sin cambiar nada del script. Regla de selección,
fijada aquí antes de ver ningún mapa de test:

- semilla: la de r medio por tesela mediano entre las tres de la red B
  transferida (validación: Davos → Izas s123, Izas → Davos s7);
- candidatas: teselas del destino con al menos el 90 % de píxeles válidos;
- se muestran las teselas en los percentiles 50 y 25 del r por tesela de la
  red transferida, promediado sobre las tres semillas;
- columnas: HS observada, red B transferida, RF del origen, red B propia
  del destino (misma semilla); predicciones reescaladas a la media observada
  de la tesela, una escala de color por fila (0 al percentil 98 observado).

Es descriptiva: no cambia el veredicto ni ninguna decisión.

Nota (6-12-2026, mismo día): el script se renombra a `fig06_prediction_maps.py`
por la numeración de figuras del artículo; la regla y el código no cambian.
Nota (7-12-2026): vuelve a renombrarse, a `fig07_prediction_maps.py`, al
entrar antes en el texto la figura por fechas; la regla y el código no cambian.

## Registro — 6-12-2026, 21:45: resultados de la red relativa de Davos (paso 2, no decide)

Bloque `ec_davos_rel_s{42,7,123}` terminado (463/462/468 min), evaluado con el
peso best-val sin fallos (`results/entre_cuencas/eval/ec_davos_rel_*`). Como
la de Izas, se informa y no cambia el veredicto. Correlación media por
tesela, validación:

| | s7 | s42 | s123 | media ± sd | red B | RF |
|---|---|---|---|---|---|---|
| Davos → Izas (destino) | 0,444 | 0,436 | 0,444 | 0,441 ± 0,005 | 0,465 ± 0,013 | 0,415 |
| Davos propia | 0,738 | 0,732 | 0,743 | 0,738 ± 0,006 | 0,687 ± 0,039 | 0,577 |

Secundarias en Izas (red relativa / red B): SPAEF 0,151 / 0,190; r a 5 m
0,449 / 0,476; R² nivel 0,184 / 0,172; MAE nivel 0,364 / 0,365 m. Izas 2025
(descriptivo): 0,561 (red B 0,570). En Davos propia: SPAEF 0,613 / 0,555;
R² nivel 0,627 / 0,538; MAE nivel 0,297 / 0,332 m.

Lectura: en las dos cuencas la red relativa mejora en su propia cuenca y no
mejora la transferencia; en Davos → Izas baja la correlación (sigue por
encima del RF en las tres semillas). El usuario para la cola a las 21:30
tras esta evaluación: las redes conjuntas (`ec_conj_*`) y la cola extra
quedan sin lanzar hasta nueva orden.

## Registro — 7-12-2026: patrón transferido × nivel de estaciones, validación (descriptivo)

`scripts/entre_cuencas_nivel_estaciones.py --split val` (registro del
3-12-2026, 18:00), sin la red conjunta (aún entrenando; se repite al
terminar). Cambio de implementación sin cambio de cálculo: el R² y el MAE
del conjunto se acumulan con sumas por fecha y cada modelo se procesa por
separado (con todos los píxeles en memoria no cabía); en una prueba con 60
teselas los resultados son idénticos. Izas → Davos, 2 fechas, píxeles con
HS > 0,01 m, R² / MAE (m) / sesgo (m), media de semillas:

| | estaciones | factor × histórico | observado |
|---|---|---|---|
| Plano | 0,029 / 0,532 / +0,094 | 0,030 / 0,513 / −0,092 | 0,029 / 0,513 / −0,096 |
| RF de Izas | 0,297 / 0,433 / +0,128 | 0,342 / 0,407 / −0,063 | 0,341 / 0,407 / −0,067 |
| Red B de Izas | 0,168 / 0,469 / +0,151 | 0,291 / 0,423 / −0,044 | 0,291 / 0,423 / −0,048 |
| Relativa de Izas | 0,144 / 0,474 / +0,151 | 0,275 / 0,428 / −0,044 | 0,276 / 0,428 / −0,048 |
| Red B de Davos (techo) | 0,433 / 0,382 / +0,175 | 0,562 / 0,330 / −0,024 | 0,562 / 0,330 / −0,028 |
| Relativa de Davos (techo) | 0,520 / 0,350 / +0,182 | 0,649 / 0,296 / −0,018 | 0,649 / 0,296 / −0,022 |

Niveles: estaciones 1,33 / 0,99 m; observado (todos los píxeles volados)
1,12 / 0,82 m; factor × histórico 1,12 / 0,83 m. Las estaciones
sobrestiman el nivel de la zona volada en las dos fechas.

## Registro — 7-12-2026: descomposición del SPAEF (descriptivo, antes de verla)

Para la sección 7.4 del artículo («patrón frente a amplitud»).
`scripts/entre_cuencas_spaef_componentes.py`: en la validación de destino
de cada dirección, por tesela, los tres términos del SPAEF de
`utils/metrics.compute_spaef` (ρ correlación; α = CV predicha / CV
observada; β intersección de histogramas estandarizados) para la red B
transferida (3 semillas) y el RF del origen, con los mismos píxeles que la
evaluación. Control: el SPAEF recompuesto debe coincidir con el de
`tesela.csv` (salvo el redondeo de las predicciones guardadas en float16).
Se informan medias y medianas por modelo y la fracción de teselas con
α < 1. No decide nada; en la confirmación se repite igual sobre los test.

## Registro — 7-12-2026: enmienda para Izas 2025-26 (antes de abrirla)

Hernán Díaz aprueba usar Izas 2025-26 como test de confirmación de Davos →
Izas (apartado 8). Se añade la enmienda 4 (8.18 a 8.21) al protocolo de
2026 (`analysis/protocolo_test_2026.md`): una sola apertura para los dos
protocolos, modelos entre cuencas añadidos, criterios sin cambios y
preparación concreta de las teselas. Las teselas se generan y se controlan
sin evaluar ningún modelo; la evaluación es la confirmación, con todo
congelado (`results/entre_cuencas/CONGELADO.json`). Borrador previo:
`analysis/propuesta_confirmacion_entre_cuencas.md`.

## Registro — 7-12-2026: Izas 2025-26 preparada para la confirmación

Teselas, canales y controles de Izas 2025-26 hechos sin evaluar ningún
modelo (detalle en el registro del 7-12-2026 de
`analysis/protocolo_test_2026.md`): 423 teselas de test, config
`configs/entre_cuencas/ec_izas_2026.yaml`. Los scripts de figuras 5 a 7, el
resumen (`--fase confirmacion`) y la descomposición del SPAEF (`--split
test`) leen 2025-26 como test de Izas en la confirmación; la regla de los
mapas (registro del 6-12-2026) no cambia. Todo sigue tras el candado de
`CONGELADO.json`.

## Registro — 7-12-2026: modelos exploratorios fuera de la confirmación

Decisión de Hernán Díaz, antes de congelar y sin haber abierto ningún test:
los modelos exploratorios (`ec_izas_sinsolape_B`, `ec_davos_n1074_B`) **no**
entran en la confirmación. Se decidieron después del veredicto de desarrollo
para analizar la asimetría; meterlos en el test multiplicaría las lecturas.
Se informan solo en validación. El H3 espacial (`ec_*_esp_B`) tampoco tiene
test de confirmación (su test es otra zona de la misma cuenca) y se queda en
validación. `scripts/run_entre_cuencas_confirmacion.sh` ya evalúa solo los
modelos de la tabla del apartado 8.

## Registro — 8-12-2026: Izas 2025-26 se abre solo para este experimento

Decisión de Hernán Díaz, antes de congelar y sin haber abierto ningún test:
se retira la apertura conjunta de la enmienda 4 del protocolo de 2026 (8.18).
La confirmación (`scripts/run_entre_cuencas_confirmacion.sh`) evalúa en
Izas 2025-26 solo los modelos de este experimento; los del protocolo de 2026
(climatología, combinación, red de dos cabezas) no forman parte de este
artículo y no se evalúan. Registro correspondiente en
`analysis/protocolo_test_2026.md` (8-12-2026). Nada más cambia: modelos,
métricas, criterios y procedimiento de congelación son los ya registrados.

## Registro — 8-12-2026: congelación de la confirmación

Todos los entrenamientos han terminado (redes B, relativas y conjunta, semillas
7, 42 y 123; RF y mejor canal de cada cuenca). Se congela con el commit de
este registro: `scripts/entre_cuencas_congelar.py` escribe
`results/entre_cuencas/CONGELADO.json` con ese commit y las huellas SHA-256 de
pesos, RF, canal, zona común de Izas y ficheros de nivel de Davos. A
continuación se ejecuta una sola vez `scripts/run_entre_cuencas_confirmacion.sh`:
Izas → Davos en el test de Davos (2024-2026) y Davos → Izas en Izas 2025-26,
con los modelos de la tabla del apartado 8 (sin exploratorios, registro del
7-12-2026). Después no se cambia ningún modelo, dato ni criterio.


## Registro — 12-12-2026: semillas adicionales de la red B de Davos

Decisión de Hernán Díaz (11-12-2026), posterior a la confirmación del 8-12-2026:
tres semillas más (1, 2 y 3) de la red B de Davos, copia exacta de
`ec_davos_B_s42.yaml` salvo la semilla, para tener seis semillas en la
comparación con la red relativa en Davos. La confirmación del 8-12-2026 y su
`CONGELADO.json` no cambian. Al terminar las tres, se congelan aparte
(`scripts/entre_cuencas_congelar_extra.py` → `CONGELADO_semillas_extra.json`,
con el HEAD de ese momento y las huellas de sus pesos) y
`scripts/run_entre_cuencas_semillas_extra_test.sh` las evalúa con los mismos
cálculos que las semillas 7, 42 y 123: desarrollo (Izas val, también con la
norma de Davos; Davos val; Izas 2025) y test (Davos → Izas en Izas 2025-26, con
la norma de Izas y con la de Davos; test de Davos como referencia dentro de la
cuenca). Estos resultados de test son posteriores a la confirmación y se
declaran como tales; no cambian ningún criterio ni decisión ya tomada.
