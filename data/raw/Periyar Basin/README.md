# Periyar Basin (Mullaperiyar – Idukki, Idamalayar lateral), August 2018 — data collected so far

Unzip at the root of the code folder (`efmarl/`). Status as of 19 Dec 2026.
Primary source used: CWC (2018) *Study Report: Kerala Floods of August 2018*
(https://sdma.kerala.gov.in/wp-content/uploads/2020/08/CWC-Report-on-Kerala-Floods.pdf).
Download the PDF and keep it in this folder (`CWC_Kerala_Floods_2018.pdf`); cite table / section numbers.

## Contents

| File | Content | Use |
|---|---|---|
| `reservoir_parameters_cwc.csv` | live / gross storage, FRL, MDDL, MWL (Table 6 + text) | `configs/basins/periyar_2018.yaml` |
| `catchment_areas_cwc.csv` | sub-catchments (Table 8) mapped to simulator series q_in1, q_lat, q_loc | splitting flows |
| `rainfall_15-17aug2018_cwc.csv` | 1-, 2-, 3-day areal rainfall (Table 8) | validation of ERA5 / IMERG |
| `event_benchmarks.csv` | 27 dated values: Idukki levels, inflow peak 2532 m3/s, releases, Mullaperiyar releases, Idamalayar, Neeleswaram peak ~8800 m3/s | validation of the simulation |
| `era5land/era5land_tp_periyar_basinmean_2018-08_hourly_utc.csv` | ERA5-Land hourly precipitation, basin mean, 1–31 Aug 2018 (UTC), 744 h, no gaps (Earth Engine export) | meteorological forcing. NOTE: 15–17 Aug total = 211 mm vs 584 mm areal rainfall in CWC Table 8 -> strong underestimation; record the averaging polygon used in Earth Engine |
| `imerg/imerg_v07_tp_periyar_basinmean_2018-08_hourly_utc.csv` | GPM IMERG V07 hourly precipitation, basin mean, 1–31 Aug 2018 (UTC), 744 h complete | forcing / cross-check. 15–17 Aug total 155 mm (ERA5-Land 211 mm, CWC gauges 584 mm) |
| `rainfall_daily_comparison_imerg_era5land.csv` | daily totals of both products | check; hourly correlation 0.76 |
| `glofas/glofas_v4_historical_dis24_periyar_2018-08.nc` (+ v5) | GloFAS historical, consolidated, daily mean discharge (dis24), Aug 2018, cropped to the Periyar | validation of simulated discharge at Neeleswaram / reservoir inflows (daily means). Not forecast evidence |
| `glofas/glofas_v4_reforecast_dis24_periyar_2018-08.nc` | GloFAS v4 reforecast (ensemble: 'number' dimension), dis24, Aug 2018, cropped | forecast evidence m_F (calibrates the 51-member generator). Check issue dates / members / lead times on your computer |
| `flood_extent/periyar_2018_S1_floodmask_RAW_no_slope_mask.tif` | Sentinel-1 flood mask, ~20 m, WGS84, 76.15-77.45 E / 9.25-10.35 N; 1602 km2 flagged | RAW: contains radar-shadow false positives on the Western Ghats slopes and speckle - re-export with slope + speckle filtering (gee/flood_maps.js) before use |
| `neeleswaram_alert_levels_cwc.csv` | Neeleswaram warning 9.00 m / danger 10.00 m (CWC table of 19/12/2026) | thresholds of the downstream frame; confirm for 2018 |
| `cwc_current/CWC_Kerala_flood_alert_table_2026-12-19.jpg` | the CWC table image | source of the thresholds |
| `ksdma_hourly_readings_LEADS_to_verify.csv` | 8 hourly readings 9–11 Aug 2018 (Idukki, Idamalayar) | leads: verify on the original KSDMA posts before use |
| `secondary_notes_KSDMA_newspaper_UNVERIFIED.txt` | AI summary of KSDMA posts / newspapers | leads only — do not cite |
| `configs/basins/periyar_2018.yaml` | live storages updated from CWC | simulator |

## Still missing (needed before Periyar results can be produced)

1. Hourly (or 3-hourly) series 8–20 Aug 2018: Idukki inflow, release, level/storage; Mullaperiyar
   release/level; Idamalayar release — KSEB Dam Safety, TN WRD (the CWC report prints none: Figs. 3–5 are plots only).
   Fallback: digitise CWC Fig. 4 (Idukki) / Fig. 5 (Idamalayar) / Fig. 3 (Neeleswaram), disclosed as digitised.
2. Neeleswaram hourly discharge — CWC Southern Rivers Organisation / India-WRIS.
3. Q_safe at Neeleswaram: CWC warning and danger levels + rating curve (not in the report).
4. Mullaperiyar FRL, gross storage, spillway capacity (TN WRD; level 142 ft limit at the time).
5. Spillway capacities of Idukki/Cheruthoni and Idamalayar; level–storage curves.
6. Bulletins as issued with times: CWC flood forecasts, IMD warnings, KSEB / KSDMA red-orange alerts (8–20 Aug).
7. GloFAS reforecasts (data_prep/download_glofas.py).
8. Check the averaging polygon of the IMERG / ERA5-Land exports: both are far below the CWC areal rainfall (155 / 211 vs 584 mm, 15-17 Aug).
   Use the Periyar catchment up to Neeleswaram (4035 km2) and keep the polygon file.
10. GloFAS historical and reforecast received - verify the reforecast contents (script in data/raw/periyar/glofas/CHECK.md).
11. Sentinel-1 flood mask: re-export with slope mask (< 5 deg), permanent-water exclusion and speckle filtering.
9. Monthly KSEB Dam Safety statistics for August 2018 (daily 07:00 levels, inflow, outflow) - dams.kseb.in.
