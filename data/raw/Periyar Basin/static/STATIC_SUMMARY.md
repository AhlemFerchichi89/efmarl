# Static layers — periyar (summaries added 20 Dec 2026)

| Layer | Key values |
|---|---|
| MERIT Hydro | max upstream area 6 178 km²; channel width mean 249 m / max 5 749 m (the max is backwater/lake, not channel); elevation 0–2 673 m |
| SRTM 1″ | elevation mean 471 m, max 2 685 m; slope mean 10.9°; 40.7 % of the area has slope ≤ 5° |
| ESA WorldCover (proxy for 2018) | tree 72.7 %, permanent water 11.9 %, grassland 7.7 %, cropland 4.8 %, built-up 2.0 %, wetland 0.9 % |
| JRC GSW occurrence ≥ 75 % | 1 822 km² permanent water |
| Region used | ≈ 17 352 km² |

⚠ **Region:** 17 352 km² is about three times the Periyar basin.
The ~1 800–2 000 km² of permanent water (GSW and WorldCover) is mostly the Vembanad backwaters and the sea along the coast, not reservoirs.
For the paper, either recompute over the Periyar catchment polygon, or state that the values refer to the study region, not the basin.
⚠ **SRTM minimum −36 m:** this is a data artefact at the coast or on water (voids). Ignore it.


**WorldCover version:** v200 is the **2021** map; v100 is the 2020 map. The flag in the file says
"proxy_2020", so check which version you exported.
- If it is v200, write in the paper: "ESA WorldCover 2021 (v200) used as a proxy for the 2018 land cover".
- If it is v100, write "2020 (v100)" instead.

**Still needed:** these are summaries. To compute the river lengths and the Muskingum K, the gridded export
`static_periyar.tif` from `gee/static_layers.js` is still needed. Then run `python data_prep/river_lengths.py periyar`.

Files in this folder:
- `merit_hydro_summary_periyar.csv`
- `srtm_summary_periyar.csv`
- `worldcover_v200_area_summary_periyar.csv` (class names and % shares added)
- `jrc_gsw_permwater75_summary_periyar.csv`
