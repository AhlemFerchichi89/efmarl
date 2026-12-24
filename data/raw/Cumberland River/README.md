# Cumberland River (Cordell Hull – Old Hickory, J. Percy Priest local), May 2010 — data collected so far

Unzip at the root of the code folder (`efmarl/`). Status as of 20 Dec 2026.

## Contents

| File | Content | Use / remarks |
|---|---|---|
| `era5land/era5land_tp_cumberland_basinmean_2010-05_hourly_utc.csv` | ERA5-Land hourly precipitation, basin mean, 1–31 May 2010 (UTC), 744 h complete; tiny negative values (round-off) set to 0 when used | forcing. 1–2 May total 73 mm |
| `imerg/imerg_v07_tp_cumberland_basinmean_2010-05_hourly_utc.csv` | GPM IMERG V07 hourly, basin mean, 744 h complete | forcing / cross-check. 1–2 May total 132 mm; hourly correlation with ERA5-Land 0.65 |
| `rainfall_daily_comparison_imerg_era5land.csv` | daily totals of both | check |
| `modis/cumberland_2010_MOD09GQ_median_red_nir.tif` | MODIS MOD09GQ 250 m median reflectance (2 bands, int16), 88.60–84.20 W / 35.50–37.32 N, BigTIFF | intermediate product, not a flood mask |
| `modis/cumberland_2010_MOD09GQ_ratio.tif` | band ratio (float32), same grid | intermediate product; threshold it (or use the Global Flood Database) to obtain the flood extent |
| `configs/basins/cumberland_2010.yaml` | configuration (still VERIFY values) | simulator |

Both rainfall products are well below the gauge totals reported for 1–2 May 2010 (about 13.6 in / ~345 mm at
Nashville, NWS service assessment); much of the basin received less than Nashville, but record the averaging
polygon and compare with NLDAS-2 / gauge data before use.

## Still missing

1. Hourly reservoir data 25 Apr – 15 May 2010 (inflow, outflow, pool elevation): Cordell Hull, Old Hickory,
   J. Percy Priest — CWMS / Access2Water (office LRN) or a USACE LRN request; elevation–storage tables.
2. Daily check data: ResOpsUS (Steyaert et al., 2022) for the three dams.
3. Nashville (USGS 03431500): daily values (data_prep/download_usgs_usace.py) + flood stage 40 ft -> Q_safe via the rating.
4. Reservoir attributes to replace VERIFY values (USACE / GRanD).
5. Bulletins as issued with times: NWS Nashville (OHX) FLW / FLS products, 28 Apr – 10 May 2010 (Iowa Environmental Mesonet archive).
6. GloFAS reforecast (ensemble) and GloFAS historical, cropped to N 36.5 / W -87.1 / S 35.9 / E -85.6.
7. Flood extent: threshold the MODIS ratio or export the Global Flood Database event (gee/flood_maps.js, CASE='cumberland').
8. NLDAS-2 hourly forcing (cited in the paper).

Not included: ResORR-main.zip (method code only; its Cumberland test data folder is not in the archive and covers 2019, not 2010).
