"""GloFAS / EFAS river-discharge forecasts (CEMS Early Warning Data Store, ewds.climate.copernicus.eu).
NOTE: operational 51-member archives do not cover every past event; for 2010 and 2018 the
11-member reforecasts ("cems-glofas-reforecast") are the available product. The simulator's
ensemble generator (src/efmarl/env/events.py) can be calibrated on these files instead
(set forecast_npz in the basin YAML after running data_prep/build_forecast_npz.py).
   pip install cdsapi ; python data_prep/download_glofas.py"""
import os
import cdsapi
import yaml

ev = yaml.safe_load(open("data_prep/events.yaml"))
c = cdsapi.Client(url="https://ewds.climate.copernicus.eu/api")
os.makedirs("data/raw/glofas", exist_ok=True)
for name, e in ev.items():
    y, m = e["start_utc"][:4], e["start_utc"][5:7]
    lo1, la1, lo2, la2 = e["bbox"]
    c.retrieve("cems-glofas-reforecast", {
        "system_version": ["version_4_0"], "hydrological_model": ["lisflood"], "product_type": ["control_reforecast", "ensemble_perturbed_reforecast"],
        "variable": "river_discharge_in_the_last_24_hours", "hyear": [y], "hmonth": [m],
        "hday": [f"{d:02d}" for d in range(1, 32)], "leadtime_hour": [str(h) for h in range(24, 241, 24)],
        "area": [la2, lo1, la1, lo2], "data_format": "netcdf"}, f"data/raw/glofas/{name}.nc")
