"""Fetch any missing IMD rainfall years in parallel (the IMD server is slow per connection). Same retries as step 0."""
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imdlib as imd

socket.setdefaulttimeout(300)
ROOT = Path(__file__).resolve().parents[1]
IMD_DIR = ROOT / "data/raw/imd"
FULL_SIZES = {25425900, 25495560}     # bytes of a complete 365-/366-day 0.25 deg rain file


def fetch(y):
    f = IMD_DIR / "rain" / f"{y}.grd"
    for attempt in range(1, 31):
        if f.exists() and f.stat().st_size in FULL_SIZES:
            return y, "ok"
        try:
            imd.get_data("rain", y, y, fn_format="yearwise", file_dir=str(IMD_DIR))
        except Exception as e:
            print(f"rain {y}: attempt {attempt} failed ({type(e).__name__})", flush=True)
            time.sleep(min(30 * attempt, 120))
    return y, "FAILED"


def main():
    missing = [y for y in range(1990, 2016)
               if not ((IMD_DIR / "rain" / f"{y}.grd").exists()
                       and (IMD_DIR / "rain" / f"{y}.grd").stat().st_size in FULL_SIZES)]
    print("missing:", missing, flush=True)
    with ThreadPoolExecutor(4) as ex:
        for y, status in ex.map(fetch, missing):
            print(y, status, flush=True)
    bad = [y for y in missing if not (IMD_DIR / "rain" / f"{y}.grd").exists()]
    if bad:
        raise SystemExit(f"still missing: {bad}")


if __name__ == "__main__":
    main()
