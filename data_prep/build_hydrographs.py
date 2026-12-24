"""Assemble the 240-h hourly reference forcing used by the simulator:
     data/processed/<basin>_<year>_hourly.csv  with columns hour, q_in1, q_lat, q_loc (m3/s)

Inputs: data/raw/<basin>/*.csv as described in data_prep/sources.yaml (time, value).
  q_in1 : inflow to the upstream reservoir (observed, or back-calculated
          Q_in = Q_out + dV/dt from storage and release records)
  q_lat : lateral / tributary inflow entering the downstream reservoir
  q_loc : unregulated local flow (and lateral dams, e.g. Idamalayar, Percy Priest) at the control point
Pre-processing as in Section 4.1: hourly resampling; gaps < 3 h linearly interpolated; longer
gaps flagged and imputed by upstream-downstream mass balance (here: from the other series,
see impute_mass_balance) - check every imputed block manually.
   python data_prep/build_hydrographs.py rur"""
import sys
import numpy as np
import pandas as pd
import yaml

basin = sys.argv[1]
ev = yaml.safe_load(open("data_prep/events.yaml"))[basin]
src = yaml.safe_load(open("data_prep/sources.yaml"))[basin]
t0 = pd.Timestamp(ev["start_utc"], tz="UTC")
idx = pd.date_range(t0, periods=240, freq="h")


def load(spec):
    if spec is None:
        return pd.Series(0.0, index=idx)
    if isinstance(spec, (int, float)):
        return pd.Series(float(spec), index=idx)
    df = pd.read_csv(spec["file"])
    s = pd.Series(df[spec.get("value", "value")].to_numpy(float),
                  index=pd.to_datetime(df[spec.get("time", "time")], utc=True)).sort_index()
    s = s * spec.get("factor", 1.0)                       # e.g. cfs -> m3/s = 0.0283168
    if spec.get("kind") == "storage_mcm":                 # back-calculate inflow from storage + release
        out = load(spec["release"])
        s = s.resample("h").mean().interpolate(limit=2)
        s = (s.diff() * 1e6 / 3600.0).reindex(idx) + out
    s = s.resample("h").mean().reindex(idx)
    s = s.interpolate(limit=2, limit_area="inside")       # gaps < 3 h
    if s.isna().any():
        print(f"WARNING {spec['file']}: {int(s.isna().sum())} hours still missing (longer gaps) -> impute")
    return s


q = {k: load(src.get(k)) for k in ("q_in1", "q_lat", "q_loc")}
out = pd.DataFrame({"hour": np.arange(240), **{k: v.to_numpy() for k, v in q.items()}})
if out.isna().any().any():
    raise SystemExit("missing values remain - complete the mass-balance imputation before using the file")
year = ev["start_utc"][:4]
out.to_csv(f"data/processed/{basin}_{year}_hourly.csv", index=False)
print(out.describe())
