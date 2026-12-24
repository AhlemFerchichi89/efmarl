"""River length between the dams and the control point from MERIT Hydro D8 flow directions,
and the Muskingum K that follows from it (Section 4.2: K = L / v, X = 0.2).

Input : data/raw/<basin>/static/static_<basin>.tif   (exported by gee/static_layers.js)
Output: data/raw/<basin>/static/river_lengths_<basin>.csv  and a printout to paste into the config.
   pip install tifffile imagecodecs numpy
   python data_prep/river_lengths.py cumberland
"""
import csv
import math
import sys

import numpy as np
import tifffile
import yaml

POINTS = {   # same coordinates as gee/static_layers.js (lon, lat); first = most upstream
    "rur": [("Urft Dam", 6.42008, 50.60333), ("Schwammenauel Dam", 6.44458, 50.63794),
            ("Control point (Rur gauge, approx.)", 6.36, 50.92)],
    "periyar": [("Mullaperiyar Dam", 77.1448, 9.5293), ("Idukki Dam", 76.9688, 9.8437),
                ("CWC Neeleswaram (approx.)", 76.47, 10.18)],
    "cumberland": [("Cordell Hull Dam", -85.9441, 36.2922), ("Old Hickory Dam", -86.6589, 36.2919),
                   ("USGS 03431500 Nashville", -86.7781, 36.1683)],
}
STEP = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
RES = 1 / 1200          # 3 arc-seconds
R_EARTH = 6371000.0
SPEEDS = (1.0, 2.0, 3.0)  # flood-wave speed, m/s


def snap(upa, r, c, radius=8):
    """Move a point to the cell with the largest upstream area within `radius` cells (on the main river)."""
    r0, r1 = max(r - radius, 0), min(r + radius + 1, upa.shape[0])
    c0, c1 = max(c - radius, 0), min(c + radius + 1, upa.shape[1])
    win = upa[r0:r1, c0:c1]
    i, j = np.unravel_index(np.nanargmax(win), win.shape)
    return r0 + i, c0 + j


def trace(d8, lat0, r, c, target, max_steps=200000):
    """Follow D8 directions from (r, c) until `target` is reached; return length in m or None."""
    length = 0.0
    seen = set()
    for _ in range(max_steps):
        if (r, c) == target:
            return length
        if abs(r - target[0]) <= 1 and abs(c - target[1]) <= 1:   # adjacent cell: finish
            dr, dc = target[0] - r, target[1] - c
            lat = math.radians(lat0 - r * RES)
            return length + R_EARTH * math.radians(RES) * math.hypot(dr, dc * math.cos(lat))
        code = int(d8[r, c])
        if code not in STEP or (r, c) in seen:
            return None
        seen.add((r, c))
        dr, dc = STEP[code]
        lat = math.radians(lat0 - (r + dr / 2) * RES)
        length += R_EARTH * math.radians(RES) * math.hypot(dr, dc * math.cos(lat))
        r, c = r + dr, c + dc
        if not (0 <= r < d8.shape[0] and 0 <= c < d8.shape[1]):
            return None
    return None


def main(basin):
    ev = yaml.safe_load(open("data_prep/events.yaml"))[basin]
    lon0, lat0 = ev["bbox"][0], ev["bbox"][3]
    path = f"data/raw/{basin}/static/static_{basin}.tif"
    img = tifffile.imread(path)            # (rows, cols, bands) or (bands, rows, cols)
    if img.shape[0] == 8:
        img = np.moveaxis(img, 0, -1)
    d8, upa = img[..., 0], img[..., 1].astype(float)
    cells = []
    for name, lon, lat in POINTS[basin]:
        r, c = int((lat0 - lat) / RES), int((lon - lon0) / RES)
        rs, cs = snap(upa, r, c)
        cells.append((name, rs, cs, upa[rs, cs]))
        print(f"{name:40s} snapped {abs(rs - r) + abs(cs - c):2d} cells, upstream area {upa[rs, cs]:9.0f} km2")
    rows = []
    for (n1, r1, c1, _), (n2, r2, c2, _) in zip(cells[:-1], cells[1:]):
        L = trace(d8, lat0, r1, c1, (r2, c2))
        if L is None:
            print(f"!! no D8 path from {n1} to {n2}: check the coordinates / snapping radius")
            continue
        ks = [L / v / 3600 for v in SPEEDS]
        rows.append([n1, n2, round(L / 1000, 1)] + [round(k, 1) for k in ks])
        print(f"{n1} -> {n2}: river length {L / 1000:.1f} km; K = "
              + ", ".join(f"{k:.1f} h at {v:.0f} m/s" for k, v in zip(ks, SPEEDS)))
    out = f"data/raw/{basin}/static/river_lengths_{basin}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["from", "to", "length_km", "K_h_1ms", "K_h_2ms", "K_h_3ms"])
        w.writerows(rows)
    print("written", out)
    print("Use K at ~2 m/s (flood wave) for k_reach*_h in configs/basins/*.yaml; X = 0.2.")


if __name__ == "__main__":
    main(sys.argv[1])
