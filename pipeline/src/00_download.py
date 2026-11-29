"""Step 0: download raw inputs that can be fetched programmatically.

- IMD daily gridded rainfall (0.25 deg) and max/min temperature (1 deg), 1990-2015, via imdlib (IMD Pune).
- India district boundaries (geoBoundaries IND ADM2, ODbL 1.0).
The ICRISAT yield file is added manually (Mendeley DOI 10.17632/ywp3y5j9vv.1).
"""
import sys
import time
import urllib.request
from pathlib import Path

import socket

import imdlib as imd

socket.setdefaulttimeout(180)   # never hang forever on a dead connection

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
Y0, Y1 = 1990, 2015
GEO_BASE = ("https://www.geoboundaries.org/data/snapshots/1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc"
            "/gbOpen/IND/{lvl}/geoBoundaries-IND-{lvl}.geojson")


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research-download)"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())


def main():
    bdir = RAW / "boundaries"; bdir.mkdir(parents=True, exist_ok=True)
    for lvl in ("ADM2", "ADM1"):   # districts, and states (to resolve same-named districts)
        gj = bdir / f"geoBoundaries-IND-{lvl}.geojson"
        if not gj.exists():
            print("downloading", lvl, "boundaries ..."); fetch(GEO_BASE.format(lvl=lvl), gj)
    for var in ("tmax", "tmin", "rain"):
        vdir = RAW / "imd" / var
        missing = [y for y in range(Y0, Y1 + 1) if not (vdir / f"{y}.grd").exists() and not (vdir / f"{y}.GRD").exists()]
        for y in missing:
            for attempt in range(1, 41):          # IMD server sometimes drops connections or goes down; retry ~1 h
                try:
                    imd.get_data(var, y, y, fn_format="yearwise", file_dir=str(RAW / "imd"))
                    break
                except Exception as e:
                    print(f"{var} {y}: attempt {attempt} failed ({type(e).__name__}); retrying", flush=True)
                    time.sleep(min(30 * attempt, 120))
            else:
                raise RuntimeError(f"could not download {var} {y}")
        print(var, "complete"); sys.stdout.flush()


if __name__ == "__main__":
    main()
