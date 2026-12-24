# GloFAS — Cumberland (checked 20 Dec 2026)

Read with `data_prep/mini_h5.py`, a pure-Python netCDF-4 reader (or with xarray locally).

| File | Content | Status |
|---|---|---|
| glofas_v4_historical_dis24_cumberland_2010-05.nc | avg_dis, daily, 31 days (1–31 May 2010), 12×30 cells at 0.05°, 35.925–36.475 N, 87.075–85.625 W | OK (v4 = operational version for the paper) |
| glofas_v5_historical_dis24_cumberland_2010-05.nc | same, GloFAS v5 | OK (sensitivity check only) |
| glofas_v5_uparea_cumberland.nc | upstream area (m²) on the same grid | OK, used to locate the cells |
| *(not kept)* data_version-5.0_control / perturbed.nc | operational **forecast** issued 9 Dec 2026 (steps 24–240 h) | WRONG PERIOD — re-download the **reforecast** for 2010 |

Time convention: `valid_time` marks the end of the 24-h mean, so 2010-05-02 00:00 is the mean for 1 May.
The CSV is already shifted to the day of the mean.

Cells matched by upstream area (nominal areas are approximate; check them against USACE/USGS):
see `glofas_cells_cumberland.csv`.
- Cordell Hull 20 962 km²
- Old Hickory 30 246 km²
- J. Percy Priest 2 329 km²
- Nashville 33 323 km²

Peak daily means:

| Site | v4 | v5 |
|---|---|---|
| Nashville | 1622 m³/s on 4 May | 1087 on 5 May |
| Old Hickory | 1238 (4 May) | 1085 |
| Cordell Hull | 716 (4 May) | 751 |
| Percy Priest | 455 (3 May) | 44, which looks wrong (reservoir retention) |

These look low for a record flood. Compare them with the USGS 03431500 daily means before using them.

Missing:
- 28–30 April 2010, needed for the event window that starts on 28 April: re-download with April days 25–30 added.
- Reforecast (51-member ensemble) for the event.
