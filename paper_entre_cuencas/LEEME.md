# Artículo entre cuencas (Davos ↔ Izas) — borrador

Borrador en LaTeX (elsarticle, Computers & Geosciences) del experimento
registrado en `analysis/protocolo_entre_cuencas.md`. Esquema y escenarios en
`analysis/esquema_paper_entre_cuencas.md`.

## Marcas del borrador (en `main.tex`)

- `\dev{x}` (azul): cifra de **desarrollo** (validación de destino). Se
  queda como resultado de desarrollo o la sustituye la confirmación.
- `\pend{x}` (rojo): resultado aún no disponible (cola en marcha o
  confirmación sin hacer).
- `\todo{x}` (naranja): dato que tienen que poner o verificar los autores.

Antes del envío: ninguna marca roja ni naranja, y `\dev` redefinido a texto
normal.

## Compilar

    cd paper_entre_cuencas
    pdflatex main && bibtex main && pdflatex main && pdflatex main && pdflatex main
    python ~/.claude/skills/escribir-papers/chk_compila.py

## Verificar las cifras

    python paper_entre_cuencas/verificar_numeros.py     (desde la raíz del worktree)

Recalcula cada cifra desde `results/entre_cuencas/eval/*/tesela.csv` y
`fecha.csv` y busca el literal en la sección. Las comprobaciones de cifras
que se repiten en el texto llevan contexto (`ctx`) para no aceptar la misma
cifra en otro sitio; ampliar el anclaje al redactar. Código de salida 1 si
hay algún FALLO.

## Pendiente

- Resultados: redes relativas y conjunta (H4), sin solape y n1074,
  importancia por grupos, nivel de estaciones, confirmación.
- El control de la permutación con el mejor canal (0,391 → 0,002) no está
  guardado en `eval/`: repetirlo con `entre_cuencas_eval.py --modelo
  canal_davos --permuta topo1` (y `sx`) cuando la cola deje memoria.
- Figuras: ninguna hecha (lista en el esquema).
- Datos por confirmar con los autores: plataforma y procesado de los mapas
  de Izas, superficie y altitudes de Davos, fuente de la cobertura de nieve
  en cada cuenca, geometría de las particiones espaciales.
- Bibliografía: las entradas heredadas de `paper_computers_geosciences`
  casi no tienen DOI; añadirlos y comprobar que resuelven. Las nuevas
  (buhrle2023, roberts2017, meyer2021, nosek2018, gascoin2019) tienen DOI
  escrito de memoria: verificar.
- Autores, afiliaciones, CRediT, declaración de IA: los deciden los autores.
