"""Shared constants and paths. Everything the live app computes is anchored to these definitions."""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"

# --- label definition (PMFBY-style): failure = yield < 80% of the reference yield, i.e. anomaly <= -20%
FAIL_THRESHOLD = -20.0
# --- advisory bands on P(failure); chosen on 2000-2004 validation years in the original project
AMBER, RED = 0.20, 0.40
# --- growth stages of kharif rice: (month, day) start/end, inclusive
STAGES = {"pre": ((6, 1), (6, 30)), "early": ((7, 1), (7, 31)), "mid": ((8, 1), (9, 15)), "late": ((9, 16), (10, 31))}
REF_YEARS = (1990, 2004)          # normals / SPEI reference period (before every test year)
LAST_LABEL_YEAR = 2022            # last year with published district yields

# --- limits for live training on a free CPU
MAX_JOB_SECONDS = 90
MAX_CONCURRENT_JOBS = 2
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
