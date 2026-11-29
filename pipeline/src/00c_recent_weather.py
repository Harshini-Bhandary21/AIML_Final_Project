"""Download recent IMD weather for the live forecast.

* 2016-2025: yearly archive files (rain 0.25 deg, tmax/tmin 1 deg) -> data/raw/imd/<var>/<year>.grd  (same as training data)
* 2026 kharif (1 Jun - 31 Oct): IMD real-time daily files (rain 0.25 deg, tmax/tmin 0.5 deg) -> data/raw/imd_rt/
"""
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imdlib as imd

socket.setdefaulttimeout(300)
ROOT = Path(__file__).resolve().parents[1]
IMD, RT = ROOT / "data/raw/imd", ROOT / "data/raw/imd_rt"


def retry(fn, label, tries=20):
    for a in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            print(f"{label}: attempt {a} failed ({type(e).__name__})", flush=True)
            time.sleep(min(20 * a, 120))
    raise RuntimeError(f"failed: {label}")


def yearly(job):
    var, y = job
    f = IMD / var / f"{y}.grd"; F = IMD / var / f"{y}.GRD"
    if (f.exists() and f.stat().st_size > 1e6) or (F.exists() and F.stat().st_size > 1e6):
        return f"{var} {y} ok"
    retry(lambda: imd.get_data(var, y, y, fn_format="yearwise", file_dir=str(IMD)), f"{var} {y}")
    return f"{var} {y} ok"


def realtime(var):
    retry(lambda: imd.get_real_data(var, "2026-06-01", "2026-10-31", file_dir=str(RT)), f"rt {var}")
    return f"rt {var} 2026 ok"


def main():
    RT.mkdir(parents=True, exist_ok=True)
    jobs = [(v, y) for y in range(2016, 2026) for v in ("rain", "tmax", "tmin")]
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(yearly, jobs):
            print(msg, flush=True)
        for msg in ex.map(realtime, ["rain", "tmax", "tmin"]):
            print(msg, flush=True)
    print("recent weather complete", flush=True)


if __name__ == "__main__":
    main()
