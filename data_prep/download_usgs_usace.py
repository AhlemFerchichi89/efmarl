"""Cumberland (2010): USGS NWIS daily values at 03431500 (verification) and USACE CWMS
hourly project data (Cordell Hull, Old Hickory, J. Percy Priest) via the public CWMS Data API.
   pip install dataretrieval requests pandas ; python data_prep/download_usgs_usace.py"""
import os
import pandas as pd
import requests
from dataretrieval import nwis

os.makedirs("data/raw/cumberland", exist_ok=True)
dv = nwis.get_record(sites="03431500", service="dv", start="2010-04-20", end="2010-05-20", parameterCd="00060")
dv.to_csv("data/raw/cumberland/usgs_03431500_daily.csv")
# 1) find the exact time-series identifiers in the LRN (Nashville District) catalogue
API = "https://cwms-data.usace.army.mil/cwms-data"
for proj in ("CORDELL HULL", "OLD HICKORY", "J PERCY PRIEST"):
    r = requests.get(f"{API}/catalog/TIMESERIES", params={"office": "LRN", "like": f"{proj}.*Flow.*1Hour.*",
                     "page-size": 50}, headers={"Accept": "application/json;version=2"}, timeout=60)
    print(proj, [e["name"] for e in r.json().get("entries", [])])
# 2) put the chosen identifiers here and download (Flow-In / Flow-Out / Stor)
TS = {}   # e.g. {"cordell_in": "<id from catalogue>", "cordell_out": "...", "oldhickory_out": "...", ...}
for key, name in TS.items():
    r = requests.get(f"{API}/timeseries", params={"name": name, "office": "LRN", "begin": "2010-04-25T00:00:00Z",
                     "end": "2010-05-15T00:00:00Z", "unit": "SI"}, headers={"Accept": "application/json;version=2"}, timeout=120)
    vals = r.json()["values"]
    pd.DataFrame(vals, columns=["epoch_ms", "value", "quality"]).to_csv(f"data/raw/cumberland/{key}.csv", index=False)
