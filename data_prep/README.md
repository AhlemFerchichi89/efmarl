# Data preparation (run on your own computer; needs internet)

| Layer | Source | Script / action |
|---|---|---|
| Reservoir attributes | WVER, KSEB, Tamil Nadu WRD, USACE documents; GRanD v1.3 | `fill_from_grand.py` → copy into `configs/basins/*.yaml`, set `verified: true` |
| Precipitation forcing | ERA5 (CDS), GPM IMERG (NASA Earthdata), DWD RADOLAN (Rur), NLDAS-2 (Cumberland) | `download_era5.py`; IMERG/RADOLAN/NLDAS via their portals |
| Discharge / reservoir operation | LANUV NRW + WVER (Rur), India-WRIS/CWC + KSEB (Periyar), USACE CWMS + USGS NWIS 03431500 (Cumberland) | `download_usgs_usace.py`; others by portal / request |
| Ensemble forecasts | EFAS (Rur), GloFAS (Periyar, Cumberland) via the CEMS Early Warning Data Store | `download_glofas.py` |
| Bulletins (text evidence) | warnings as issued: DWD / NRW (Rur), CWC / IMD / KSDMA (Periyar), NWS Nashville (Cumberland) | fill `data/raw/<basin>/bulletins.csv`, run `build_bulletins.py` |
| Flood extents (context / validation only) | Sentinel-1 GRD, Sentinel-2, MODIS / Global Flood Database, JRC GSW, CEMS EMSR517 | `gee/flood_maps.js` (Earth Engine) |
| Terrain / network | MERIT Hydro, SRTM 1", ESA WorldCover | used for reach lengths → Muskingum K |

Then:
```bash
python data_prep/build_hydrographs.py rur        # -> data/processed/rur_2021_hourly.csv
python data_prep/build_bulletins.py rur          # -> data/processed/rur_2021_bulletins.jsonl
```
(same for `periyar`, `cumberland`). Keep every raw file: it is part of the released material.

**If you recover the original data from your old computer, copy it into `data/raw/` and only
re-run the two build scripts.**

| Static layers: MERIT Hydro, SRTM, JRC GSW, ESA WorldCover (+ NLDAS-2 for Cumberland) | Earth Engine | `gee/static_layers.js` → `data/raw/<basin>/static/`; then `river_lengths.py <basin>` gives the river lengths and Muskingum K |
| DWD RADOLAN RW (Rur) | opendata.dwd.de | `download_radolan.py` → `data/raw/rur/radolan/` |
