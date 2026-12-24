"""Build the time-stamped bulletin corpus (textual evidence) for one event.

Input  : data/raw/<basin>/bulletins.csv  with columns
         issue_time_utc, text, source  (one row per OFFICIAL bulletin / warning AS ISSUED)
Output : data/processed/<basin>_<year>_bulletins.jsonl  {"hour": h, "text": ..., "source": ...}

Rules (no temporal leakage, Reviewer 3):
 * only bulletins issued during the event window, with their original issue time;
 * copy the warning text as issued - do NOT use retrospective sentences from post-event
   reports (NRW report, CWC Kerala report, IMD report, NWS service assessment are used
   only as archives that reproduce the issued warnings with their times);
 * the simulator shows a bulletin at decision step t only if hour <= t.
   python data_prep/build_bulletins.py rur"""
import json
import sys
import pandas as pd
import yaml

basin = sys.argv[1]
ev = yaml.safe_load(open("data_prep/events.yaml"))[basin]
t0 = pd.Timestamp(ev["start_utc"], tz="UTC")
df = pd.read_csv(f"data/raw/{basin}/bulletins.csv")
df["t"] = pd.to_datetime(df.issue_time_utc, utc=True)
df = df[(df.t >= t0) & (df.t < t0 + pd.Timedelta(hours=240))].sort_values("t")
year = ev["start_utc"][:4]
with open(f"data/processed/{basin}_{year}_bulletins.jsonl", "w") as f:
    for _, r in df.iterrows():
        h = int((r.t - t0) / pd.Timedelta(hours=1))
        f.write(json.dumps({"hour": h, "text": str(r.text).strip(), "source": r.get("source", "")}) + "\n")
print(len(df), "bulletins written")
