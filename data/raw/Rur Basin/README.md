# Rur Basin (Urft – Schwammenauel), July 2021 — data collected so far

Unzip at the root of the code folder (`efmarl/`): files land in `data/raw/rur/`, `data/processed/`
and `configs/basins/`. Status as of 19 Dec 2026.

## Contents

| File | Content | Source | Use |
|---|---|---|---|
| `data/raw/rur/Rur_Urft_Schwammenauel_July2021_Data-v3.xlsx` | dam fact sheet, July 2021 peak figures, 72-h rainfall, digitised preliminary hydrographs, empty hourly template, audit | WVER fact sheets and event slides (compiled) | parameters, validation; digitised curves only as a disclosed fallback |
| `data/raw/rur/dam_parameters_wver_factsheet.csv` | storages, levels, retention space, spillway capacities | WVER fact sheets | `configs/basins/rur_2021.yaml` |
| `data/raw/rur/wver_daily/*.csv` (20 series) + `INDEX.csv` | daily inflow, outflow, water level, rainfall, operating-plan levels; Urft, Hauptsee, Obersee | WVER measurement portal export (ts_id in INDEX.csv) | operating-plan levels (warning/target levels), normal conditions. **Period: 20 Dec 2021 – Dec 2026, July 2021 NOT included** |
| `data/raw/rur/efas/efas_dis06_v4_2021.nc` | EFAS v4 river discharge (6-h mean) | CEMS Early Warning Data Store | forecast evidence m_F — check area, dates and ensemble members first |
| `data/raw/rur/efas/efas_dis06_v5_rerun.nc` | EFAS v5 discharge (later model version) | CEMS EWDS | sensitivity only (not available in July 2021) |
| `data/raw/rur/bulletins.csv` | WVER update 19 Jul 2021 21:00 CEST (English translation) | WVER website | textual evidence |
| `data/raw/rur/bulletins_pending_time.csv` | WVER release on the Schwammenauel overflow | WVER | textual evidence once the publication time is known |
| `data/raw/rur/event_benchmarks.csv` | 15 measured values from the WVER bulletins (releases, overflow, Juelich 184 m3/s ...) | WVER bulletins | validation of the simulation |
| `data/processed/rur_2021_bulletins.jsonl` | corpus built by `data_prep/build_bulletins.py` | — | read by the simulator |
| `configs/basins/rur_2021.yaml` | Rur configuration with WVER fact-sheet values, operating-plan levels, station coordinates | — | simulator |

## Still missing (needed before the Rur results can be produced)

1. Hourly WVER series 10–20 Jul 2021 (inflow, outflow, storage / level) for Urft, Hauptsee, Obersee — request quoting the ts_id values in `wver_daily/INDEX.csv`.
2. LANUV ELWAS-WEB: hourly discharge (Q) at Juelich and at an upstream Urft gauge; flood thresholds -> Q_safe.
3. Dead storage and level-storage curves (to convert levels to normalised storage).
4. Urft spillway figure to settle: 220 (design) vs 270 (WVER bulletin) vs ~350 m3/s (workbook).
5. Bulletins issued BEFORE the peak, full German text + time: LANUV Hydrologische Lageberichte 1–7
   (No. 1: 13.07.2021 13:30), WVER Eilmeldungen 15.07 18:30 and 16.07 00:00; time of the overflow release.
6. EFAS check: Rur area, runs 10–16 Jul 2021, 51 members ('number' dimension).
7. Hourly rainfall (ERA5 / RADOLAN / IMERG) — scripts in `data_prep/`.

Not included on purpose: Altenahr–Sinzig files (Ahr basin, not part of the study).
