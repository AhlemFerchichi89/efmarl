"""ERA5 hourly precipitation for each event window (needs a CDS account + ~/.cdsapirc).
   pip install cdsapi ; python data_prep/download_era5.py"""
import datetime as dt
import os
import cdsapi
import yaml

ev = yaml.safe_load(open("data_prep/events.yaml"))
c = cdsapi.Client()
os.makedirs("data/raw/era5", exist_ok=True)
for name, e in ev.items():
    t0 = dt.datetime.fromisoformat(e["start_utc"]) - dt.timedelta(days=5)
    days = [(t0 + dt.timedelta(days=k)) for k in range(16)]
    lo1, la1, lo2, la2 = e["bbox"]
    c.retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"], "variable": ["total_precipitation"],
        "year": sorted({d.strftime("%Y") for d in days}), "month": sorted({d.strftime("%m") for d in days}),
        "day": sorted({d.strftime("%d") for d in days}), "time": [f"{h:02d}:00" for h in range(24)],
        "area": [la2, lo1, la1, lo2], "data_format": "netcdf"},
        f"data/raw/era5/{name}.nc")
