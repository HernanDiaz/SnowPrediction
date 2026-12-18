# Cross-basin transfer of 1 m snow depth patterns (Davos ↔ Izas)

Code, configurations and per-tile results of the article

> Martínez de Quel Laya, M., Díaz Rodríguez, H., López-Moreno, J. I., Revuelto, J.
> *Deep learning snow depth mapping at 1 m: transferring learned patterns
> between the Alps and the Pyrenees*
> (submitted to Computers & Geosciences).

The repository contains only what the article uses: the ResUNet++ training
and evaluation code, the data preparation of both basins, the configuration
of every network reported, the evaluation scripts, the per-tile and per-date
results behind every table and figure, and the scripts that draw the figures
and check every number of the text against those results.

## Contents

| Folder | What it holds |
|---|---|
| `supplementary_material.pdf` | Supplementary material of the article: results for each training seed and each test date, figures of the results on the validation data, channel importance for each seed. |
| `main.py`, `data/`, `models/`, `training/`, `utils/` | Training and evaluation of the networks (`python main.py --config <yaml> --mode train`). The architecture used in the article is `resunetpp` (group normalisation, masked MSE loss); the package also holds the other architectures of the shared code base, not used here. `data/` also holds the Izas tile generation (`generate_dataset_v4_ms_sx200.py`, `regen_mapas_2024.py`, `gen_teselas_2026.py`, `patch_sat_channels.py`, `make_spatial_split_real.py`) and the wind-shelter index $S_x$ (`sx_maxus.py`, `patch_sx_maxus.py`). |
| `configs/entre_cuencas/` | One YAML per trained network: base (`B`), relative (`rel`), spatial split (`esp_B`), Davos with 1 074 tiles (`n1074_B`), Izas without overlap (`sinsolape_B`); seeds 7, 42, 123 (Davos base also 1, 2, 3). |
| `scripts/` | `run_paper.sh` (every training and evaluation of the article, in order); joint network, Random Forest, best single channel, cross-basin evaluation and permutation importance (`entre_cuencas_eval.py`), station-derived level, SPAEF components, elevation ranges, and the Davos splits (`davos_split_temporal.py`, `davos_split_espacial.py`, `davos_split_espacial_test.py`, `entre_cuencas_davos_n1074.py`; Izas without overlap: `entre_cuencas_izas_sinsolape.py`). |
| `data_prep/davos/` | Davos 1 m data set: swissALTI3D mosaics, terrain channels, HS maps, Sentinel-2 snow and cloud channels, 256 × 256 tiles. |
| `dataset_v4_ms_sx200/`, `dataset_davos_1m_v1/` | Split files (tile, date, partition); no snow depth values. |
| `results/entre_cuencas/eval/<model>__<data>/` | `tesela.csv` (one row per tile: r, SPAEF, R², MAE, …) and `fecha.csv` (one row per date) for every model and data set in the article. |
| `results/entre_cuencas/weights/` | Weights of the 30 networks of the article (epoch with the lowest validation loss); not in the git repository, only in the Zenodo record. |
| `paper/` | `sections/` (LaTeX text of the submitted article), `figscripts/` (one script per figure or table), `supplementary/` (source of `supplementary_material.pdf`) and `verify_numbers.py`, which recomputes every number of the text from `results/` and looks for it in `sections/`. |

Folder and variable names are in Spanish (`tesela` = tile, `fecha` = date,
`semilla` = seed, `franja` = strip, `nivel` = level, `cuenca` = basin).

## Data

The input rasters are not included.

- **Davos**: snow depth maps of the WSL Institute for Snow and Avalanche
  Research SLF (licence ODbL), swissALTI3D (swisstopo) and IMIS stations
  (SLF). Set `DAVOS_RAW` to the folder with the raw downloads and run
  `data_prep/davos/` in numerical order. The IMIS station series are not
  redistributed; the station-derived level needs the daily HS of the nine
  stations on the survey dates in `data_prep/davos/proc_imis/hs_en_vuelos.csv`
  (HS in cm; rows = station code, columns = date YYYYMMDD).
- **Izas**: drone snow depth maps and elevation model of IPE–CSIC, available
  on request from IPE–CSIC (a data publication is in preparation).
- **Sentinel-2**: Copernicus, via the scripts in `data_prep/`.

With the tiles in place (`<dataset>/images`, `masks`, `sat_v2`, `sx_maxus`),
every network is trained and evaluated with `bash scripts/run_paper.sh`.

The test data were opened once, after models and metrics had been frozen:
`entre_cuencas_eval.py --confirmacion` refuses to read them unless
`results/entre_cuencas/CONGELADO*.json` match the commit of the working
repository. To reproduce outside it, set `SIN_CANDADO=1`.

## Checking the numbers of the article

Run from the repository root (needs only `results/`, the split files and `paper/sections/`):

    python paper/verify_numbers.py

It prints one line per number (`OK`, `FALLO` = mismatch, `PEND` = not
verifiable from the saved results) and a final count.

## Environment

Python 3.13.3, PyTorch 2.11.0 (CUDA 12.8), scikit-learn 1.8.0, NumPy 2.4.4;
see `requirements.txt`. The experiments ran on one NVIDIA GeForce RTX 5060 Ti
(16 GB).

## Licence

Code: MIT (see `LICENSE`). Input data keep the licences of their sources (see Data).

## Citation

If you use this code or these results, please cite the article above and this
Zenodo record (see "Cite as" on the record page).
