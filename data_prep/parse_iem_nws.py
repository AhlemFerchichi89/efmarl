"""Split NWS text products downloaded from the IEM AFOS archive into bulletins.

Usage:  python data_prep/parse_iem_nws.py data/raw/cumberland/nws_iem_raw data/raw/cumberland/bulletins.csv

* Each product starts with a WMO header 'WGUSnn KOHX DDHHMM' (issue time, UTC).
* FLW/FLS products are split into their segments (one per forecast point / area, ended by '$$');
  only segments relevant to the controlled system are kept:
  Cumberland River at Celina, Carthage (Cordell Hull), Nashville (Old Hickory -> control point),
  Stones River / J. Percy Priest, plus product overviews that mention the Cumberland at Nashville.
* FFW/FFS segments are kept when their UGC list covers Davidson, Wilson, Rutherford, Sumner,
  Smith or Trousdale counties (local inflow areas of the cascade).
* The text is kept as issued; only machine codes (UGC, P-VTEC/H-VTEC, LAT...LON) are removed.
  The issue time comes from the WMO header and is cross-checked with the local-time line."""
import csv, re, sys, pathlib
from datetime import datetime, timedelta

KEEP_FF_UGC = {"037", "189", "149", "165", "159", "169"}
POINT_PAT = re.compile(r"CUMBERLAND RIVER (AT|NEAR) (NASHVILLE|CARTHAGE|CELINA)|STONES RIVER|PERCY PRIEST|OLD HICKORY|CORDELL HULL", re.I)
WMO = re.compile(r"^WGUS\d\d KOHX (\d{2})(\d{2})(\d{2})", re.M)
LOCAL = re.compile(r"^(\d{3,4}) (AM|PM) (CDT|CST) \w{3} (\w{3}) (\d{1,2}) (\d{4})", re.M)
MON = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}

def utc_from_wmo(dd, hh, mm, year=2010):
    month = 4 if int(dd) >= 20 else 5          # archive window 28 Apr - 11 May 2010
    return datetime(year, month, int(dd), int(hh), int(mm))

def utc_from_local(m):
    hm, ap, tz, mon, day, yr = m.groups()
    h, mi = int(hm[:-2]), int(hm[-2:])
    h = h % 12 + (12 if ap == "PM" else 0)
    off = 5 if tz == "CDT" else 6
    return datetime(int(yr), MON[mon], int(day), h, mi) + timedelta(hours=off)

RIVER_LIST = re.compile(r"^[A-Z .]+ (AT|NEAR|ABOVE|BELOW) [A-Z .]+ AFFECTING [A-Z .]+$")

def clean(seg):
    out = []
    skip = False
    boiler = False
    for ln in seg.splitlines():
        s = ln.strip()
        # drop the generic safety boilerplate (identical in every product)
        if s.startswith("PRECAUTIONARY/PREPAREDNESS ACTIONS"):
            boiler = True; continue
        if boiler:
            if s in ("&&", "$$") or re.match(r"^\d{3,4} (AM|PM) C[DS]T", s) or s.startswith("THE NATIONAL WEATHER SERVICE"):
                boiler = False
            else:
                continue
        # keep only the Cumberland / Stones entries of the overview river list
        if re.match(r"^([A-Z .]+ (TN|KY|AL)-)+$", s):
            continue                      # county-name header of a segment
        if RIVER_LIST.match(s) and not re.search(r"CUMBERLAND|STONES", s):
            continue
        if re.match(r"^[A-Z]{2}[CZ]\d{3}.*-\d{6}-?$", s) or re.match(r"^[A-Z]{2}[CZ]\d{3}[-0-9>A-Z]*-$", s):
            continue                      # UGC lines
        if s.startswith("/") and s.endswith("/"):
            continue                      # VTEC lines
        if s.startswith("LAT...LON"):
            skip = True; continue
        if skip and re.match(r"^[\d ]+$", s):
            continue
        skip = False
        if s in ("&&", "$$") or re.match(r"^\d{3}\s*$", s) or s.startswith(("WGUS", "FLWOHX", "FLSOHX", "FFWOHX", "FFSOHX", "TIME...MOT")):
            continue
        out.append(s)
    txt = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return txt

def products(text):
    idx = [m.start() for m in WMO.finditer(text)] + [len(text)]
    for a, b in zip(idx[:-1], idx[1:]):
        yield text[a:b]

def main(raw_dir, out_csv):
    rows, seen = [], set()
    for f in sorted(pathlib.Path(raw_dir).glob("*.txt")):
        ptype = f.name[:3]
        for prod in products(f.read_text(errors="replace")):
            m = WMO.match(prod)
            t = utc_from_wmo(*m.groups())
            lm = LOCAL.search(prod)
            if lm:
                tl = utc_from_local(lm)
                assert abs((tl - t).total_seconds()) <= 3600 * 1.1, (f.name, t, tl)
            segs = prod.split("$$")
            head = segs[0]
            # overview = text before the first UGC segment of multi-segment FLW/FLS
            first_ugc = re.search(r"^[A-Z]{2}C\d{3}", head, re.M)
            overview = head[:first_ugc.start()] if first_ugc else ""
            kept = []
            for seg in segs:
                ugc = re.findall(r"TNC(\d{3})", " ".join(re.findall(r"^TNC[\d>\-]+.*$", seg, re.M)))
                body = seg[first_ugc.start():] if (seg is head and first_ugc) else seg
                if ptype in ("FLW", "FLS"):
                    areal = re.search(r"\.KOHX\.FA\.[WY]\.", seg) and (KEEP_FF_UGC & set(_expand(seg)))
                    if POINT_PAT.search(body) or areal:
                        kept.append(body)
                else:
                    if KEEP_FF_UGC & set(_expand(seg)):
                        kept.append(body)
            if not kept:
                continue
            if ptype in ("FLW", "FLS") and overview and re.search(r"CUMBERLAND", overview):
                kept.insert(0, overview)
            txt = clean("\n\n".join(kept))
            key = (t, ptype, txt[:200])
            if key in seen or len(txt) < 40:
                continue
            seen.add(key)
            rows.append({"issue_time_utc": t.strftime("%Y-%m-%dT%H:%M:00Z"), "text": txt,
                         "source": f"NWS {ptype}OHX (IEM AFOS archive)",
                         "points": ";".join(sorted({p.upper() for p in re.findall(r"CUMBERLAND RIVER (?:AT|NEAR) (\w+)|STONES RIVER|PERCY PRIEST|OLD HICKORY", txt) if p})) or "AREAL FLOOD WARNING/ADVISORY (local inflow counties)"})
    rows.sort(key=lambda r: r["issue_time_utc"])
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["issue_time_utc", "text", "source", "points"])
        w.writeheader(); w.writerows(rows)
    print(len(rows), "bulletins ->", out_csv)

def _expand(seg):
    """Expand UGC ranges like TNC005-043>045-081-."""
    codes = []
    for line in re.findall(r"^TNC[\d>\-A-Z]+", seg, re.M):
        for part in line[3:].split("-"):
            if ">" in part:
                a, b = part.split(">")
                if a.isdigit() and b[:3].isdigit():
                    codes += [f"{i:03d}" for i in range(int(a), int(b[:3]) + 1)]
            elif part[:3].isdigit() and len(part) == 3:
                codes.append(part)
    return codes

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
