# Esquema del artículo — transferencia entre cuencas (borrador, 4-12-2026)

Documento de trabajo. **No contiene resultados de confirmación**: todas las
cifras son de desarrollo (validación de destino) y se sustituyen, sin elegir,
por las de la confirmación única (test de Davos 2024-26 e Izas 2025-26). Si
la confirmación cambia el veredicto, el título y el mensaje cambian con ella
(ver «Escenarios» al final). Fuente de cada cifra:
`results/entre_cuencas/resumen_desarrollo.json` y los registros fechados de
`analysis/protocolo_entre_cuencas.md`.

**Revista:** Computers & Geosciences (alternativa: Environmental Modelling &
Software).

**Título provisional (5-12-2026; con «deep learning» por ser de
informática y sin forma de pregunta, a petición del usuario):**
*Deep learning snow depth mapping at 1 m: transferring learned patterns
between the Alps and the Pyrenees* (elegido por el usuario combinando dos
propuestas). Es enunciativo pero
neutro respecto al resultado, así que vale para cualquier escenario de la
confirmación. Si se confirma la asimetría, alternativa afirmativa:
*Deep learning models of 1 m snow depth transfer asymmetrically between the
Alps and the Pyrenees: a pre-registered test*.

**Resolución de 1 m como rasgo propio.** Todo el experimento (entradas,
predicción y evaluación) es a 1 m. Es poco habitual en transferencia entre
cuencas (la mayoría de trabajos van a 5-100 m o más) y debe figurar en el
título, el resumen, las contribuciones y la sección de datos. A 1 m el
patrón incluye estructura de microrrelieve (ventisqueros, cornisas, canales)
que desaparece a resoluciones más gruesas; por eso las métricas se dan
también a 5 y 10 m (ya calculadas), para mostrar qué parte de la
transferencia depende de la escala.

## Mensaje en tres frases

1. Con mapas de profundidad de nieve a 1 m, separar patrón (dónde hay más o menos nieve) y nivel (cuánta nieve hay)
   permite preguntar si lo que aprende una red en una cuenca sirve en otra
   donde nunca se ha volado.
2. Con un contraste fijado de antemano, en las dos direcciones y frente a
   referencias fuertes (RF con las mismas entradas y el mejor canal solo), la
   red supera a las referencias en Davos → Izas pero no en Izas → Davos.
3. Lo que se transfiere es sobre todo topografía; combinado con el nivel de
   las estaciones da mapas utilizables en una cuenca no volada (Davos).

## Secciones

1. **Introduction.** Hueco: los mapas de HS a 1 m con redes se validan dentro
   de la cuenca; el caso útil es la cuenca sin vuelos. Pregunta, hipótesis
   H1-H4, contribuciones (mapas a 1 m; contraste prerregistrado bidireccional; separación
   patrón/nivel; asimetría y su diagnóstico; uso práctico con estaciones).
2. **Study sites and data.** Davos (10 fechas, 2017-26) e Izas (27 fechas,
   2021-26); 26 canales comunes (topo 1 m, Sx V1, topo 5 m, satélite v2);
   sin entrada de profundidad; teselado (con la diferencia de solape
   declarada, registro 3-12, 21:10).
3. **Methods.**
   3.1 Red (ResUNet++ de la red B), RF, mejor canal.
   3.2 Diseño: particiones, desarrollo vs confirmación, prerregistro y
       desviaciones (tabla de registros fechados como material suplementario).
   3.3 Métricas: correlación por tesela (principal), SPAEF, R² con nivel
       corregido, zona común de Izas.
   3.4 Criterios H1/H2 (3 semillas, diferencia > 2·sd).
   3.5 Paso 2 (red relativa, red conjunta) y nivel de estaciones.
4. **Results.**
   4.1 Veredicto (desarrollo → confirmación).
   4.2 Métricas secundarias: la red gana en SPAEF en las dos direcciones,
       pierde en R² con nivel corregido → discrepancia patrón/amplitud.
   4.3 Cuánto se pierde frente a la cuenca propia (H3, temporal y espacial).
   4.4 Red relativa y conjunta (H4).
   4.5 Diagnóstico de la asimetría: importancia por grupos, sin solape,
       tamaño (n1074), normalización de origen.
   4.6 Patrón transferido × nivel de estaciones (Davos).
5. **Discussion.** Por qué es asimétrica (diversidad del terreno de
   entrenamiento, papel de la topografía); límites (dos cuencas, pocas
   fechas en Davos, nivel en Izas sin referencia fiable); qué haría falta
   (más cuencas).
   **Trabajo futuro: cuántas estaciones y dónde.** El uso práctico es
   patrón transferido × nivel de estaciones; queda por determinar cuál es
   el número mínimo de estaciones, y cómo deben estar repartidas (altitud,
   orientación, abrigo), para fijar el nivel con un error aceptable. Se
   menciona aquí solo como trabajo futuro: será un artículo aparte.
   Otras líneas, solo en una frase: cuántos datos de origen hacen falta
   (vuelos, teselas, diversidad del terreno; el análisis n1074 es un primer
   punto) y más cuencas.
6. **Conclusions.**
7. **Data and code availability.** Código y configuraciones; datos de Izas
   según el acuerdo con el IPE-CSIC; datos de Davos según su licencia.

## Figuras

| # | Contenido | Origen |
|---|---|---|
| 1 | Mapa de las dos cuencas y huellas de vuelo | por hacer |
| 2 | Esquema del diseño: particiones, dos direcciones, desarrollo/confirmación | por hacer |
| 3 | Veredicto: correlación por tesela red (3 semillas) vs RF vs mejor canal, por dirección | `resumen_desarrollo.json` |
| 4 | Mapas de ejemplo en cada destino: observado, red, RF | npz de `results/entre_cuencas/pred/` |
| 5 | Distribución por tesela/fecha de la diferencia red − RF | `eval/*/tesela.csv` |
| 6 | Importancia por grupos de canales en origen y destino | cola extra |
| 7 | Patrón × nivel de estaciones: R² por fecha según el nivel | `nivel_estaciones_*.csv` |

## Tablas

| # | Contenido |
|---|---|
| 1 | Datos de cada cuenca (fechas, teselas, particiones) |
| 2 | Canales de entrada |
| 3 | Resultados principales y H1/H2 por dirección (desarrollo y confirmación) |
| 4 | Métricas secundarias (SPAEF, R² nivel, zona común, Izas 2025) |
| 5 | H3/H4: cuenca propia temporal y espacial, relativa, conjunta |
| 6 | Sensibilidades: sin solape, n1074, normalización de origen, época `_last` |
| S1 | Registro de desviaciones del protocolo (suplementario) |

## Cifras de desarrollo disponibles (validación de destino)

- Davos → Izas: red B 0,465 ± 0,013; RF 0,415; mejor canal 0,391 → H1 y H2 sí.
- Izas → Davos: red B 0,493 ± 0,005; RF 0,503; mejor canal 0,500 → H1 y H2 no.
- Cuenca propia: Izas temporal 0,600 ± 0,004 (espacial 0,638 ± 0,021);
  Davos temporal 0,687.
- Pendientes: Davos espacial, relativas, conjunta, sin solape, n1074,
  importancia, nivel de estaciones.

## Escenarios tras la confirmación

- **Se mantiene «en una dirección»:** título y mensaje de arriba.
- **H1 en las dos direcciones:** «transfiere entre cuencas»; la asimetría
  pasa a ser de magnitud.
- **H1 en ninguna:** resultado negativo publicable: la red no supera a un RF
  con las mismas entradas fuera de su cuenca; el valor está en el diseño y
  en la separación patrón/nivel. Título a cambiar.
- **Davos → Izas falla y Izas → Davos pasa:** se informa tal cual; la
  discusión de la asimetría se reescribe.
