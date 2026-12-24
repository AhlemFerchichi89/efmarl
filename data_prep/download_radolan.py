"""DWD RADOLAN RW (hourly radar precipitation, gauge-adjusted) for the Rur, July 2021.

Downloads the monthly archive from the DWD Open Data server, reads every hourly composite with wradlib,
and writes the hourly mean over the Rur bounding box (same box as ERA5 / IMERG, events.yaml).
   pip install requests wradlib numpy pandas pyyaml
   python data_prep/download_radolan.py
Output: data/raw/rur/radolan/radolan_rw_rur_2021-07_hourly_utc.csv   (time_utc, precip_mm_h)
RW time stamps are the END of the hourly interval (HH:50 UTC); they are rounded to the next full hour.
"""
import io
import os
import tarfile

import numpy as np
import pandas as pd
import requests
import wradlib as wrl
import yaml

URL = ("https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan/"
       "historical/bin/2021/RW202107.tar")
OUT = "data/raw/rur/radolan"
os.makedirs(OUT, exist_ok=True)
lon_min, lat_min, lon_max, lat_max = yaml.safe_load(open("data_prep/events.yaml"))["rur"]["bbox"]

tar_path = f"{OUT}/RW202107.tar"
if not os.path.exists(tar_path):
    print("downloading", URL)
    with requests.get(URL, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tar_path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)

grid = wrl.georef.get_radolan_grid(900, 900, wgs84=True)        # (900, 900, 2) lon, lat
mask = ((grid[..., 0] >= lon_min) & (grid[..., 0] <= lon_max)
        & (grid[..., 1] >= lat_min) & (grid[..., 1] <= lat_max))
print("radar cells in the Rur box:", int(mask.sum()))

rows = []
with tarfile.open(tar_path) as tar:
    for m in sorted(tar.getmembers(), key=lambda x: x.name):
        if not m.isfile():
            continue
        data, attrs = wrl.io.read_radolan_composite(io.BytesIO(tar.extractfile(m).read()), missing=np.nan)
        t = pd.Timestamp(attrs["datetime"]).ceil("h")
        if not (pd.Timestamp("2021-07-08") <= t <= pd.Timestamp("2021-07-22")):
            continue
        rows.append((t.strftime("%Y-%m-%dT%H:00:00Z"), float(np.nanmean(np.where(mask, data, np.nan)))))
df = pd.DataFrame(rows, columns=["time_utc", "precip_mm_h"]).drop_duplicates("time_utc").sort_values("time_utc")
df.to_csv(f"{OUT}/radolan_rw_rur_2021-07_hourly_utc.csv", index=False)
print(len(df), "hours written; total", round(df.precip_mm_h.sum(), 1), "mm")
