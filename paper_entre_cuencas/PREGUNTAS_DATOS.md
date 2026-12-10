# Preguntas pendientes sobre los datos (para el artículo entre cuencas)

Cada pregunta tiene su `\todo{}` en el texto (naranja en el PDF).

## Para Jesús Revuelto (IPE-CSIC), Izas

1. **Plataforma y sensor de los vuelos 2021-2026.** ¿LiDAR en dron (qué dron y
   qué sensor, p. ej. DJI Matrice + Zenmuse L1/L2) o fotogrametría con dron?
   ¿Es igual en todas las campañas? (`03_data.tex`, párrafo Izas)
   - El resumen dice ahora solo "35 surveys"; si es LiDAR se puede volver a poner.
2. **Superficie sin nieve.** ¿Con qué modelo se resta para obtener la HS
   (vuelo propio sin nieve, PNOA, otro)? (`03_data.tex`, párrafo Izas)
3. **Precisión.** ¿Hay un error medido (RMSE frente a puntos de control,
   sondeos o TLS) y una referencia publicada que citar? (`03_data.tex`)
4. **Origen y referencia del MDE de 1 m y 5 m de Izas** (`DEMbigIzas_1m.tif`,
   sin metadatos de origen). ¿Láser aerotransportado (PNOA), vuelo propio,
   otro? ¿Qué hay que citar? (`03_data.tex`, párrafo "Terrain at 1 m" y
   tabla de fuentes `tab:sources`)
5. **Disponibilidad de los datos.** ¿Bajo petición, repositorio con DOI, o
   según el acuerdo con IPE-CSIC? (`03_data.tex` y "Code and data
   availability" en `main.tex`). Opciones, de mejor a peor para la revisión:
   - que él deposite los mapas de HS y el MDE en DIGITAL.CSIC (u otro
     repositorio con DOI) y los citemos;
   - depositar solo lo que autorice (p. ej. un subconjunto o mapas
     remuestreados);
   - "available on request from IPE-CSIC".
   Si ya están publicados en algún repositorio, el DOI para citarlo.
6. **Derivados que queremos publicar en Zenodo** junto al código: ¿podemos
   incluir los pesos de las redes entrenadas con datos de Izas y las métricas
   por tesela y fecha en Izas (CSV, sin mapas)? No pensamos subir teselas ni
   predicciones completas.
7. **Agradecimientos y financiación** de las campañas de Izas (proyectos a
   mencionar). (`main.tex`, Acknowledgments)

## Davos (resuelto con la ficha de EnviDat y Bührle et al. 2023)

8. Mapas 2022-2026: pertenecen al mismo conjunto de EnviDat
   (doi:10.16904/envidat.418), pero ni la ficha ni el artículo dan su
   precisión; el texto lo dice así. Si el SLF tiene una evaluación de esos
   años, se podría citar.
9. Superficie sin nieve: modelo del terreno de un láser aerotransportado de
   verano de 2020 (ficha de EnviDat). Resuelto.
