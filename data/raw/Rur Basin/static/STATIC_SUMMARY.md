# Static layers — rur (summaries added 20 Dec 2026)

| Layer | Key values |
|---|---|
| MERIT Hydro | max upstream area 2 155 km²; channel width mean 117 m / max 1 001 m; elevation 31.8–700.1 m |
| SRTM 1″ | elevation mean 258 m, max 701 m; slope mean 4.5°; 73.2 % of the area has slope ≤ 5° |
| ESA WorldCover v200 (2021, native for this event) | tree 38.1 %, cropland 31.2 %, grassland 20.1 %, built-up 8.5 %, bare 1.3 %, water 0.7 % |
| JRC GSW occurrence ≥ 75 % | 12.6 km² permanent water |
| Region used | ≈ 3 060 km² |

⚠ **SRTM minimum −222 m:** this is probably real. The Inden lignite open-pit mine, near Jülich, lies inside the region.
Report the elevation range without it, or say "excluding open-pit mines".
The MERIT minimum (31.8 m) is the hydrologically conditioned surface.


**WorldCover version:** v200 is the **2021** map; v100 is the 2020 map. The flag in the file says
"proxy_2020", so check which version you exported.
- If it is v200, write in the paper: "ESA WorldCover 2021 (v200) used as a proxy for the 2021 (native) land cover".
- If it is v100, write "2020 (v100)" instead.

**Still needed:** these are summaries. To compute the river lengths and the Muskingum K, the gridded export
`static_rur.tif` from `gee/static_layers.js` is still needed. Then run `python data_prep/river_lengths.py rur`.

Files in this folder:
- `merit_hydro_summary_rur.csv`
- `srtm_summary_rur.csv`
- `worldcover_v200_area_summary_rur.csv` (class names and % shares added)
- `jrc_gsw_permwater75_summary_rur.csv`
