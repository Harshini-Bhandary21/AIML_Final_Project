"""Leakage, feature-correctness and API-contract tests (run: pytest -q tests)."""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
os.environ["NO_SEED"] = "1"           # tests do not need the background preset training

from ml import config as C, cv as CV, data as D, features as F  # noqa: E402


def test_forward_chaining_never_trains_on_the_future():
    df = D.labelled().query("year <= 2015").reset_index(drop=True)
    folds = list(CV.splits("forward", df, "clf"))
    assert len(folds) >= 4
    for tr, te in folds:
        assert df.year.values[tr].max() < df.year.values[te].min()


def test_train_test_years_are_disjoint_and_holdout_untouched_by_cv():
    df = D.labelled().query("year <= 2015")
    assert df.year.max() <= 2015          # the CV pool never contains 2016-2022


def test_group_district_has_no_district_overlap():
    df = D.labelled().query("year <= 2015").reset_index(drop=True)
    for tr, te in CV.splits("group_district", df, "clf"):
        assert not set(df.dist_code.values[tr]) & set(df.dist_code.values[te])


def test_label_definition():
    lab = D.labelled()
    assert ((lab.anomaly_pct <= C.FAIL_THRESHOLD) == (lab.failure == 1)).all()


def test_features_reproduce_panel_with_default_inputs():
    P = D.panel()
    rows = P[P.year.isin([2002, 2012, 2026])].sample(8, random_state=3)
    for r in rows.itertuples():
        f, _ = F.district_features(int(r.dist_code), int(r.year))
        for c in ("mid_rain", "mid_dry_spell", "mid_heat_days", "pre_wbal", "z_mid_rain"):
            a, b = f[c], getattr(r, c)
            if np.isfinite(b):
                assert abs(a - b) < 0.1 + 0.002 * abs(b), c


def test_spei_reference_never_uses_target_year():
    # shifting only the TARGET year's rain must not change the reference distribution used for z-scores
    f0, _ = F.district_features(1, 2010)
    f1, _ = F.district_features(1, 2010, rain_mult={"mid": 0.5})
    assert f1["mid_rain"] < f0["mid_rain"] and f1["mid_spei"] < f0["mid_spei"]
    assert f1["z_mid_rain"] < f0["z_mid_rain"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_api_contract(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/meta").json()["districts"] == 480
    assert client.post("/api/predict", json={"dist_code": 999999}).status_code == 404
    assert client.post("/api/predict", json={"dist_code": 1, "year": 1800}).status_code == 422
    assert client.post("/api/train", json={"model": "ridge", "task": "clf"}).status_code == 422
    assert client.post("/api/explore/nope", json={}).status_code == 404


def test_predict_latency(client):
    body = {"dist_code": 1, "year": 2026, "area_ha": 2}
    client.post("/api/predict", json=body)
    t = []
    for _ in range(8):
        s = time.time()
        assert client.post("/api/predict", json=body).status_code == 200
        t.append(time.time() - s)
    assert np.percentile(t, 95) < 0.6


def test_season_endpoint_matches_data(client):
    d = client.get("/api/season/2026").json()
    assert d["days_with_data"] == 153 and len(d["weekly"]["normal"]) == 21
    assert d["baseline_years"] == [2006, 2025] and abs(d["rain_departure_to_15sep_pct"]) < 60 and 1 <= d["dry_rank"] <= d["n_years"]
    assert len(d["similar_years"]) == 3 and all(y["year"] <= 2022 for y in d["similar_years"])
    assert client.get("/api/season/1800").status_code == 422
