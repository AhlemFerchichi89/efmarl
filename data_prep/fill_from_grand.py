"""Fill reservoir capacities from the Global Reservoir and Dam Database (GRanD v1.3).
Download either GRanD_dams_v1_3.shp or the GDW v1 consensus database (GDW_barriers_v1_0.shp,
which contains all GRanD dams with the same attribute names) from globaldamwatch.org into data/raw/grand/.
   pip install pyshp pyyaml ; python data_prep/fill_from_grand.py
Prints CAP_MCM and coordinates; copy the ACTIVE storage (authority data) into configs/basins/*.yaml.
GRanD gives TOTAL capacity - active storage must come from WVER / KSEB / TNWRD / USACE documents."""
import glob
import shapefile

shp = sorted(glob.glob("data/raw/grand/**/GRanD_dams*.shp", recursive=True)
             + glob.glob("data/raw/grand/**/GDW_barriers*.shp", recursive=True))
assert shp, "put GRanD_dams_v1_3.shp or GDW_barriers_v1_0.shp under data/raw/grand/"
r = shapefile.Reader(shp[0])
print("reading", shp[0])
f = [x[0] for x in r.fields[1:]]
want = ["URFT", "RUR", "SCHWAMMENAUEL", "MULLAPERIYAR", "IDUKKI", "IDAMALAYAR", "CORDELL", "OLD HICKORY", "PERCY PRIEST"]
for rec in r.records():
    d = dict(zip(f, rec))
    name = f"{d.get('DAM_NAME', '')} {d.get('RES_NAME', '')}".upper()
    if any(w in name for w in want):
        print(d.get("DAM_NAME"), "|", d.get("RES_NAME"), "| CAP_MCM", d.get("CAP_MCM"),
              "| lat", d.get("LAT_DD"), "lon", d.get("LONG_DD"), "| year", d.get("YEAR", d.get("YEAR_DAM")), "| GRAND_ID", d.get("GRAND_ID"))
