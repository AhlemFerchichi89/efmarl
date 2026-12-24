# Static layers — cumberland (summaries added 20 Dec 2026)

| Layer | Key values |
|---|---|
| MERIT Hydro | max upstream area **524 675 km²**; channel width mean 257 m / max 2 411 m; elevation 94.5–1 072 m |
| SRTM 1″ | elevation mean 252 m, max 1 078 m; slope mean 6.5°; 52.6 % of the area has slope ≤ 5° |
| ESA WorldCover (proxy for 2010) | tree 63.7 %, grassland 22.0 %, cropland 10.6 %, permanent water 2.3 %, built-up 1.3 % |
| JRC GSW occurrence ≥ 75 % | 1 457 km² permanent water |
| Region used | ≈ 78 833 km² |

⚠ **Region too large:** the whole Cumberland basin is only about 46 000 km². A maximum upstream area of 525 000 km² means the region reaches the **Ohio River**.
The study area is the box in events.yaml (35.9–36.5 N, 87.1–85.6 W), where the largest upstream area is about 33 300 km² at Nashville.
Recompute over that box or the Cumberland-above-Nashville catchment before quoting these numbers.
⚠ **SRTM minimum −37 m:** this is an artefact. Ignore it.


**WorldCover version:** v200 is the **2021** map; v100 is the 2020 map. The flag in the file says
"proxy_2020", so check which version you exported.
- If it is v200, write in the paper: "ESA WorldCover 2021 (v200) used as a proxy for the 2010 land cover".
- If it is v100, write "2020 (v100)" instead.

**Still needed:** these are summaries. To compute the river lengths and the Muskingum K, the gridded export
`static_cumberland.tif` from `gee/static_layers.js` is still needed. Then run `python data_prep/river_lengths.py cumberland`.

Files in this folder:
- `merit_hydro_summary_cumberland.csv`
- `srtm_summary_cumberland.csv`
- `worldcover_v200_area_summary_cumberland.csv` (class names and % shares added)
- `jrc_gsw_permwater75_summary_cumberland.csv`
